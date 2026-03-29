import torch


def precompute_pos_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6):
    """
    功能: precompute_pos_cis 函数。
    输入数据形状:
    - `dim`: 形状见类型注解或调用约定。
    - `end`: 形状见类型注解或调用约定。
    - `theta`: 形状见类型注解或调用约定。
    输出数据形状:
    - 返回值: 形状见返回类型注解或调用约定。
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    pos_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return pos_cis


def apply_rotary_emb(xq, xk, pos_cis):
    """
    功能: apply_rotary_emb 函数。
    输入数据形状:
    - `xq`: 形状见类型注解或调用约定。
    - `xk`: 形状见类型注解或调用约定。
    - `pos_cis`: 形状见类型注解或调用约定。
    输出数据形状:
    - 返回值: 形状见返回类型注解或调用约定。
    """
    def unite_shape(pos_cis, x):
        """
        功能: unite_shape 函数。
        输入数据形状:
        - `pos_cis`: 形状见类型注解或调用约定。
        - `x`: 形状见类型注解或调用约定。
        输出数据形状:
        - 返回值: 形状见返回类型注解或调用约定。
        """
        ndim = x.ndim
        assert 0 <= 1 < ndim
        assert pos_cis.shape == (x.shape[1], x.shape[-1])
        shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
        return pos_cis.view(*shape)

    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    pos_cis = unite_shape(pos_cis, xq_)
    xq_out = torch.view_as_real(xq_ * pos_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * pos_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    功能: repeat_kv 函数。
    输入数据形状:
    - `x`: 形状见类型注解或调用约定。
    - `n_rep`: 形状见类型注解或调用约定。
    输出数据形状:
    - 返回值: 形状见返回类型注解或调用约定。
    """
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )
