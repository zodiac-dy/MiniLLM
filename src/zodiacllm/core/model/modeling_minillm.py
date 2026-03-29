from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .LMConfig import LMConfig
from .modules.block import MiniLLMBlock
from .modules.moe import MOEFeedForward
from .modules.mor import MoRFeedForward
from .modules.norm import RMSNorm
from .ops import precompute_pos_cis


class MiniLLMLM(PreTrainedModel):
    config_class = LMConfig

    def __init__(self, params: LMConfig = None):
        """
        功能: __init__ 函数。
        输入数据形状:
        - `params`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        self.params = params or LMConfig()
        super().__init__(self.params)
        self.vocab_size, self.n_layers = params.vocab_size, params.n_layers
        self.tok_embeddings = nn.Embedding(params.vocab_size, params.dim)
        self.dropout = nn.Dropout(params.dropout)
        # Build layers: new block-based repeat mapping if n_block is provided, else optional repeat-layer sharing.
        if getattr(params, 'n_block', None) is not None and params.n_block > 0:
            # Blocked pattern: each block has 8 virtual layers with mapping [0,1,2,3,1,2,3,4] to 5 unique physical layers
            pattern = [0, 1, 2, 3, 1, 2, 3, 4]
            n_block = params.n_block
            self.layers_unique = nn.ModuleList()
            self.layers = nn.ModuleList()
            self.layer_index_map = []
            for b in range(n_block):
                # 5 unique layers per block
                base = len(self.layers_unique)
                block_unique = [MiniLLMBlock(base + i, params) for i in range(5)]
                self.layers_unique.extend(block_unique)
                # expand virtual layers for this block using mapping to this block's unique layers
                for idx in pattern:
                    phys_idx = base + idx
                    self.layers.append(self.layers_unique[phys_idx])
                    self.layer_index_map.append(phys_idx)
        elif getattr(params, 'repeat_layer', False):
            # Pattern: 0,1,2,3,1,2,3,4 over virtual layers [0..n_layers-1]
            # Unique physical blocks are 0..4; if n_layers < 5, fall back to normal distinct layers.
            if self.n_layers >= 5:
                self._phys_layers = 5
                # Create 5 unique blocks (0..4)
                unique_blocks = [MiniLLMBlock(i, params) for i in range(self._phys_layers)]
                self.layers_unique = nn.ModuleList(unique_blocks)
                # Build virtual->physical index map
                layer_index_map = [(v if v < 4 else ((v - 4) % 4) + 1) for v in range(self.n_layers)]
                self.layer_index_map = layer_index_map
                # Expose a proxy list that indexes into unique blocks
                self.layers = nn.ModuleList([self.layers_unique[idx] for idx in self.layer_index_map])
            else:
                # For small n_layers, keep distinct blocks
                self.layers = nn.ModuleList([MiniLLMBlock(l, params) for l in range(self.n_layers)])
                self.layer_index_map = list(range(self.n_layers))
        else:
            self.layers = nn.ModuleList([MiniLLMBlock(l, params) for l in range(self.n_layers)])
            self.layer_index_map = list(range(self.n_layers))
        self.norm = RMSNorm(params.dim, eps=params.norm_eps)
        self.output = nn.Linear(params.dim, params.vocab_size, bias=False)
        self.tok_embeddings.weight = self.output.weight
        self.register_buffer("pos_cis",
                             precompute_pos_cis(dim=params.dim // params.n_heads, theta=params.rope_theta),
                             persistent=False)
        self.OUT = CausalLMOutputWithPast()

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                **args):
        """
        功能: forward 函数。
        输入数据形状:
        - `input_ids`: 形状见类型注解或调用约定。
        - `past_key_values`: 形状见类型注解或调用约定。
        - `use_cache`: 形状见类型注解或调用约定。
        - `**args`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = args.get('start_pos', 0)
        h = self.dropout(self.tok_embeddings(input_ids))
        pos_cis = self.pos_cis[start_pos:start_pos + input_ids.size(1)]
        past_kvs = []
        use_ckpt = bool(getattr(self.params, 'gradient_checkpointing', False)) and self.training and (h.requires_grad)
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint
        for l, layer in enumerate(self.layers):
            if use_ckpt:
                # checkpoint 只支持 Tensor 输出；我们仅对隐状态 h 做检查点，缓存不做检查点以降低复杂度
                def _layer_fn(x, pos):
                    """
                    功能: _layer_fn 函数。
                    输入数据形状:
                    - `x`: 形状见类型注解或调用约定。
                    - `pos`: 形状见类型注解或调用约定。
                    输出数据形状:
                    - 返回值: 形状见返回类型注解或调用约定。
                    """
                    out, kv = layer(x, pos, past_key_value=past_key_values[l], use_cache=use_cache)
                    # 将 kv 暂存到外部列表，保持与未 checkpoint 时一致
                    past_kvs.append(kv)
                    return out
                h = checkpoint(_layer_fn, h, pos_cis, use_reentrant=False)
            else:
                h, past_kv = layer(
                    h, pos_cis,
                    past_key_value=past_key_values[l],
                    use_cache=use_cache
                )
                past_kvs.append(past_kv)
        logits = self.output(self.norm(h))
        # When layers are shared, aux_loss should be accumulated once per unique block per call.
        if hasattr(self, 'layers_unique'):
            aux_loss = sum(
                b.feed_forward.aux_loss for b in self.layers_unique 
                if isinstance(b.feed_forward, (MOEFeedForward, MoRFeedForward))
            )
        else:
            aux_loss = sum(
                l.feed_forward.aux_loss for l in self.layers 
                if isinstance(l.feed_forward, (MOEFeedForward, MoRFeedForward))
            )
        self.OUT.__setitem__('logits', logits)
        self.OUT.__setitem__('aux_loss', aux_loss)
        self.OUT.__setitem__('past_key_values', past_kvs)
        return self.OUT

    @torch.inference_mode()
    def generate(self, input_ids, eos_token_id=2, max_new_tokens=1024, temperature=0.75, top_p=0.90,
                 stream=False, rp=1., use_cache=True, pad_token_id=0, **args):
        # 流式生成
        """
        功能: generate 函数。
        输入数据形状:
        - `input_ids`: 形状见类型注解或调用约定。
        - `eos_token_id`: 形状见类型注解或调用约定。
        - `max_new_tokens`: 形状见类型注解或调用约定。
        - `temperature`: 形状见类型注解或调用约定。
        - `top_p`: 形状见类型注解或调用约定。
        - `stream`: 形状见类型注解或调用约定。
        - `rp`: 形状见类型注解或调用约定。
        - `use_cache`: 形状见类型注解或调用约定。
        - `pad_token_id`: 形状见类型注解或调用约定。
        - `**args`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        if stream:
            return self._stream(input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, **args)

        # 直接生成
        generated = []
        for i in range(input_ids.size(0)):
            non_pad = input_ids[i][input_ids[i] != pad_token_id].unsqueeze(0)
            out = self._stream(non_pad, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, **args)
            tokens_list = [tokens[:, -1:] for tokens in out]
            gen = torch.cat(tokens_list, dim=-1) if tokens_list else non_pad
            full_sequence = torch.cat([non_pad, gen], dim=-1)
            generated.append(full_sequence)
        max_length = max(seq.size(1) for seq in generated)
        generated = [
            torch.cat(
                [seq, torch.full((1, max_length - seq.size(1)), pad_token_id, dtype=seq.dtype, device=seq.device)],
                dim=-1)
            for seq in generated
        ]
        return torch.cat(generated, dim=0)

    def _stream(self, input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, **args):
        """
        功能: _stream 函数。
        输入数据形状:
        - `input_ids`: 形状见类型注解或调用约定。
        - `eos_token_id`: 形状见类型注解或调用约定。
        - `max_new_tokens`: 形状见类型注解或调用约定。
        - `temperature`: 形状见类型注解或调用约定。
        - `top_p`: 形状见类型注解或调用约定。
        - `rp`: 形状见类型注解或调用约定。
        - `use_cache`: 形状见类型注解或调用约定。
        - `**args`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        start, first_seq, past_kvs = input_ids.shape[1], True, None
        while input_ids.shape[1] < max_new_tokens - 1:
            if first_seq or not use_cache:
                out, first_seq = self(input_ids, past_key_values=past_kvs, use_cache=use_cache, **args), False
            else:
                out = self(input_ids[:, -1:], past_key_values=past_kvs, use_cache=use_cache,
                           start_pos=input_ids.shape[1] - 1, **args)
            logits, past_kvs = out.logits[:, -1, :], out.past_key_values
            logits[:, list(set(input_ids.tolist()[0]))] /= rp
            logits /= (temperature + 1e-9)
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('Inf')
            input_ids_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            input_ids = torch.cat((input_ids, input_ids_next), dim=1)
            yield input_ids[:, start:]
            if input_ids_next.item() == eos_token_id:
                break
