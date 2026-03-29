# myllm 使用说明（中文）

myllm 是一个可复用、模块化的个人大语言模型（LLM）训练与推理项目，支持 SFT、RLHF、PPO/DPO、知识蒸馏、分布式训练、激活检查点、BPE 分词等多种主流方法，适合课程实验、研究验证与个人定制开发。环境配置与 MiniLLM 完全兼容。

---

## 1. 环境依赖安装
建议使用 conda 环境，依赖与 MiniLLM 保持一致：

```bash
conda create -n minillm python=3.9 -y
conda activate minillm
conda install -c conda-forge pyarrow

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# 50系显卡用户：
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

如需开发/测试，安装开发依赖：
```bash
pip install -r requirements-dev.txt
```

---

## 2. 目录结构
- `src/zodiacllm/`：核心代码（模型、分布式、训练、推理、分词、RL、蒸馏等子模块）
- `demo/`：各类功能最小演示脚本（SFT、RLHF、PPO/DPO、蒸馏、分布式、激活检查点、分词等）
- `tests/`：单元测试
- `requirements.txt`：主依赖
- `requirements-dev.txt`：开发/测试依赖
- `pyproject.toml`：项目配置

---

## 3. 主要功能与脚本示例

### 3.1 SFT（监督微调）
- 脚本：`demo/sft_dataset_demo.py`
- 用法：
  ```bash
  python demo/sft_dataset_demo.py
  ```

### 3.2 RLHF（人类反馈强化学习）
- 脚本：`demo/rlhf_demo.py`
- 用法：
  ```bash
  python demo/rlhf_demo.py --make_dummy  # 生成演示数据
  python demo/rlhf_demo.py  # 训练 RLHF
  ```

### 3.3 PPO/DPO/GRPO 偏好对齐
- 脚本：`demo/ppo_dpo_demo.py`
- 用法：
  ```bash
  python demo/ppo_dpo_demo.py --method dpo
  ```

### 3.4 知识蒸馏
- 脚本：`demo/distillation_demo.py`
- 用法：
  ```bash
  python demo/distillation_demo.py
  ```

### 3.5 分布式训练与激活检查点
- 数据并行/分布式：`demo/data_parallel_demo.py`
- 激活检查点：`demo/activation_checkpoint_demo.py`

### 3.6 BPE 分词训练
- 脚本：`demo/bpe_training_demo.py`

---

## 4. 运行与开发建议
- 推荐使用 Linux/WSL/AGX Orin 环境，支持多卡分布式。
- 训练/推理脚本均支持自定义模型、分词器、数据路径等参数。
- 代码结构清晰，便于二次开发与功能扩展。

---

## 5. 数据与模型
- 支持 Hugging Face 分词器与模型格式，兼容主流开源数据集。
- 可参考 MiniLLM 数据集下载与处理方式。

---

## 6. 致谢
本项目代码与思路参考自 [MiniLLM](https://github.com/liuhanzuo/MiniLLM)

---

如有问题或建议，欢迎 issue 或联系作者。