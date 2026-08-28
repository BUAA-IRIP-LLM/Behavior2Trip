<div align="center">

# Behavior2Trip: Towards Personalized Travel Planning via User Behavior Trajectory

**[EMNLP 2026 Findings]**

<p>
  <a href="https://arxiv.org/abs/2608.26807">📄 arXiv</a>
</p>

</div>

---

## 📣 Latest News

- **[Aug 2026]** 🎉 Our paper *Behavior2Trip: Towards Personalized Travel Planning via User Behavior Trajectory* has been accepted at **EMNLP 2026 Findings**!

---

## 💡 Overview

<div align="center">
  <img src="assets/method.png" width="95%">
</div>

Existing travel planning agents either rely on explicit user instructions or engage in multi-turn clarification to elicit preferences. Both overlook the rich behavioral signals latent in users' past behaviors, which implicitly encode their preferences. To bridge this gap, we introduce:

- **Behavior-Aware Travel Planning**: a new task that infers user preferences directly from past behaviors and generates personalized travel plans, without requiring active user input.
- **Behavior2Trip**: a benchmark constructed from one of the largest Chinese online travel platforms, comprising **11,400 instances**. Each instance contains an average of **39.8 past user behaviors** spanning **14 attributes** across **5 preference dimensions**, grounded in a sandbox environment with **80.6k real-world POIs**.
- **B2T-Agent**: an RL-based agent built upon Qwen3-8B, trained with GRPO on a multi-turn rollout framework on top of [RL-Factory](https://github.com/Simple-Efficient/RL-Factory). Its rollout is a *structured action sequence* over three action types — **external tool use** (MCP-based travel search tools), **internal memory management** (a key-value memory module), and **chain-of-thought reasoning** — concluding with the final travel plan. Training is supervised by a *multi-component reward* that combines an incorrect-action penalty with a format-gated travel plan reward.

---

## 🏃 Quick Start

### 1. Environment Setup

| Component | Version |
|-----------|---------|
| CUDA | ≥ 12.0 (recommended 12.4) |
| Python | ≥ 3.10 (recommended 3.10) |
| PyTorch | 2.6.0 |
| vLLM | 0.8.5 |
| Transformers | 4.51.3 |
| Ray | 2.46.0 |

```bash
# Create a new conda environment
conda create -n behavior2trip python=3.10
conda activate behavior2trip

# 1. Core dependencies
pip install accelerate bitsandbytes datasets deepspeed==0.16.4 \
    einops flash-attn==2.7.0.post2 isort jsonlines loralib \
    optimum packaging peft pynvml>=12.0.0 \
    ray[default]==2.46.0 tensorboard torch==2.6.0 \
    torchmetrics tqdm transformers==4.51.3 \
    transformers_stream_generator wandb wheel

# 2. vLLM (required for Qwen3 rollout)
pip install vllm==0.8.5

# 3. Qwen-Agent (tool calling framework)
pip install "qwen-agent[code_interpreter]==0.0.22"

# 4. MCP (tool server protocol)
pip install mcp==1.9.0

# 5. Additional dependencies
pip install llama_index bs4 pymilvus infinity_client codetiming \
    tensordict==0.6.0 omegaconf torchdata==0.10.0 \
    hydra-core easydict dill python-multipart json5

# 6. Install this repo (no-deps to avoid overriding pinned versions)
pip install -e . --no-deps
```

We also provide a full pinned dependency list in `requirements.txt`.

### 2. Data Preparation

> **TODO**: We are preparing the release of the Behavior2Trip dataset, tool backend data, and evaluation code. In compliance with company policies, sensitive user and merchant information is being removed from the released assets. Please stay tuned.

### 3. Training

Edit `main_grpo.sh` to set your model path and output directory:

```bash
export MODEL_PATH=/path/to/Qwen3-8B    # or "Qwen/Qwen3-8B" for HuggingFace auto-download
export RESULT_DIR=/path/to/output
```

Then launch training:

```bash
bash main_grpo.sh
```

Key configurable arguments in the script:

| Argument | Default | Description |
|----------|---------|-------------|
| `trainer.n_gpus_per_node` | 8 | GPUs per node |
| `trainer.nnodes` | 8 | Number of nodes |
| `actor_rollout_ref.rollout.n` | 8 | Rollout samples per prompt (GRPO group size) |
| `actor_rollout_ref.rollout.max_turns` | 15 | Max multi-turn steps per episode |
| `actor_rollout_ref.rollout.keep_history_turns` | 2 | Context window: keep last N turns |
| `actor_rollout_ref.env.tool_manager` | `qwen3` | Tool manager (`qwen3` for Qwen3 models) |
| `actor_rollout_ref.env.enable_thinking` | `True` | Enable `<think>` reasoning tokens |
| `trainer.total_epochs` | 5 | Training epochs |

For single-node runs (e.g. 8× A100), change `trainer.nnodes=1`.

### 4. Project Structure

```
code/
├── envs/
│   ├── travel.py                 # TravelEnv: reward computation
│   ├── base.py                   # Env base class + multi-turn step loop
│   ├── tool_manager/
│   │   └── qwen3_manager.py      # QwenManager: tool parsing, execution, memory
│   ├── tools/                    # MCP travel search tools + Memory
│   └── configs/
│       └── mcp_tools.pydata      # MCP tool config (Memory excluded; registered in-process)
├── verl/                         # verl RL training framework
├── main_grpo.sh                  # main training launch script
└── requirements.txt              # full pinned dependency list
```

To add or remove tools, edit `envs/configs/mcp_tools.pydata` following the existing format:

```python
{'mcpServers': {
    'MyTool': {
        'command': 'python3',
        'args': ['envs/tools/MyTool.py']
    }
}}
```

---

## 📄 Citation

If you find this work helpful, please cite our paper:

```bibtex
@misc{cheng2026behavior2trippersonalizedtravelplanning,
      title={Behavior2Trip: Towards Personalized Travel Planning via User Behavior Trajectory}, 
      author={Zihao Cheng and Yingyu Shan and Hongru Wang and Zeming Liu and Xinyi Wang and Xiangrong Zhu and Yuhang Guo and Wei Lin and Yunhong Wang},
      year={2026},
      eprint={2608.26807},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.26807}, 
}
```

---

## 🤝 Acknowledge

This training implementation builds upon [RL-Factory](https://github.com/Simple-Efficient/RL-Factory) and [verl](https://github.com/volcengine/verl). Tool calling is implemented with [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent) and the [Model Context Protocol](https://modelcontextprotocol.io/). Our models are trained from [Qwen3](https://github.com/QwenLM/Qwen3). We thank Meituan for the support of this work, and express our sincere gratitude to these projects for their invaluable contributions to the open-source community.
