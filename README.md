# HTA: Hist-Travel-Agent

Code for the paper **"HistoRecTravel: Towards Personalized Travel Planning via User Behavior Trajectory"**.

HTA is trained with GRPO on a multi-turn rollout framework built on top of [verl](https://github.com/volcengine/verl). The agent interacts with a set of MCP-based travel tools and an in-process memory module across multiple reasoning turns before producing a final travel plan.

---

## Requirements

| Component | Version |
|-----------|---------|
| CUDA | ≥ 12.0 (recommended 12.4) |
| Python | ≥ 3.10 (recommended 3.10) |
| PyTorch | 2.6.0 |
| vLLM | 0.8.5 |
| Transformers | 4.51.3 |
| Ray | 2.46.0 |

---

## Installation

```bash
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

---

## Data Preparation

The training pipeline expects the following files to be present **before** running:

```
code/
├── data/
│   └── travel-agent/
│       ├── train.parquet       # training split
│       └── test.parquet        # evaluation split
├── tools/                      # tool backend data (flights, hotels, etc.)
│   ├── flights/
│   │   └── apis.py
│   ├── accommodations/
│   │   └── apis.py
│   ├── restaurants/
│   │   └── apis.py
│   ├── attractions/
│   │   └── apis.py
│   ├── entertainment/
│   │   └── apis.py
│   ├── trains/
│   │   └── apis.py
│   └── weather/
│       └── apis.py
├── scripts/
│   └── travel_agent_data_preprocess/
│       └── NEXT_STEP_PROMPT.txt    # system prompt for multi-turn rollout
└── evaluation/
    └── travel_plan_evaluator_modular.py   # reward evaluator
```

> **Note:** The dataset, tool backend data, and evaluation scripts are released separately. Please download them and place them at the paths above before training.

---

## Project Structure

```
code/
├── envs/
│   ├── travel.py                 # TravelEnv: reward computation
│   ├── base.py                   # Env base class + multi-turn step loop
│   ├── tool_manager/
│   │   └── qwen3_manager.py      # QwenManager: tool parsing, execution, memory
│   ├── tools/
│   │   ├── AccommodationSearch.py
│   │   ├── AttractionSearch.py
│   │   ├── EntertainmentSearch.py
│   │   ├── FlightSearch.py
│   │   ├── RestaurantSearch.py
│   │   ├── TrainSearch.py
│   │   ├── WeatherSearch.py
│   │   └── Memory.py             # MCP server stub (in-process version used at runtime)
│   └── configs/
│       └── mcp_tools.pydata      # MCP tool config (Memory excluded; registered in-process)
├── verl/                         # verl RL training framework
├── main_grpo.sh                  # main training launch script
└── requirements.txt              # full pinned dependency list
```

---

## Training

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

---

## Reward Design

The reward function in `envs/travel.py` follows the paper (§3.2):

```
R_total = P_action + R_plan

R_plan  = R_format × (R_CC + R_UPC)

P_action = -1  if any tool or memory call returns an error
           = 0   otherwise
```

- **`R_format`**: binary check that the output JSON is structurally valid
- **`R_CC`**: commonsense constraint satisfaction rate
- **`R_UPC`**: user preference constraint satisfaction rate

---

## Tool Configuration

All travel search tools are registered as MCP stdio servers via `envs/configs/mcp_tools.pydata`. The `Memory` tool is intentionally **excluded** from that file and is instead registered in-process by `QwenManager` at runtime, so that key-value memory state persists across turns without serialization overhead.

To add or remove tools, edit `mcp_tools.pydata` following the existing format:

```python
{'mcpServers': {
    'MyTool': {
        'command': 'python3',
        'args': ['envs/tools/MyTool.py']
    }
}}
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
