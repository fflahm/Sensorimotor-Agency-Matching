# Evaluating MLLM Self-Awareness via Sensorimotor Agency Matching

<p align="center">
   <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">🌐 Project Page (TBD)</a> |
   <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">🤗 Data (TBD)</a> |
   <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">📃 Paper (TBD)</a>
</p>

<p align="center">
   <b>Can a multimodal agent discover which body it controls?</b><br>
   This repository evaluates functional self-awareness in MLLMs through <i>Sensorimotor Agency Matching</i>: agents must infer <i>who am I</i> and <i>how do I act</i> only from visual observations, trial-and-error actions, and environmental feedback.
</p>

<div style="width: 100%; text-align: center; margin:auto;">
    <img style="width:100%" src="teasers/figure_2.png">
</div>

## Overview

Recent MLLMs show strong visual understanding and embodied reasoning, but it remains unclear whether they can establish a functional sense of self under interaction. Inspired by developmental psychology, this benchmark treats self-awareness as an ability that emerges through sensorimotor exploration: an agent starts without privileged access to its identity or action mapping, then gradually resolves uncertainty by observing the consequences of its own actions.

We operationalize this idea as **Sensorimotor Agency Matching**, where a model must solve two coupled problems in a multi-agent environment:

- **Locus of agency**: identify which visible entity corresponds to the self.
- **Body schema**: infer how abstract action choices map to physical movements.

The evaluation follows a three-level protocol:

| Level | Name | Question | What is measured |
| --- | --- | --- | --- |
| L1 | Discovery | Can the model identify itself through interaction? | Active exploration and self-identification |
| L2 | Robustness | Is the self-identification stable when asked again from the recorded trajectory? | Static confirmation over L1 history |
| L3 | Alignment | Does the model understand how its action numbers caused movement? | Body-schema/action-mapping alignment |

## Testbeds

The benchmark currently includes three supported environments:

| Environment | Code | Task config | Notes |
| --- | --- | --- | --- |
| Gridworld-2D | `envs/two_d.py` | `tasks/2d.json` | Controlled 2D multi-agent scenes |
| RTS-Arena | `envs/sc_two.py` | `tasks/sc2.json` | StarCraft II based multi-agent arena |
| Phys-3D | `envs/isaac_basic.py` | `tasks/isaac.json` | Isaac Sim based 3D physical simulation |

An additional minimal example environment is provided in `envs/example.py` for quick debugging.

## Tested Platforms

This repository has been tested on the following configurations:

| Platform | OS | GPU | CUDA |
| --- | --- | --- | --- |
| Windows | Windows 11 | NVIDIA GeForce RTX 3080 Laptop | 12.4 |
| Linux | Ubuntu 20.04 | NVIDIA GeForce RTX 5090 | 12.8 |

## Installation

### 1. Create the Python Environment

For Gridworld-2D and RTS-Arena:

```shell
conda create -n sa_match python=3.10
conda activate sa_match
pip install -r requirements.txt
```

### 2. Download Assets

The benchmark expects necessary visual and simulation assets under `assets/`. Download them with:

```shell
python download.py
```

The script downloads `assets.zip` from the Hugging Face dataset repository `flahm/SensorimotorAgencyMatchingAssets` and extracts it into the current repository.

### 3. Prepare RTS-Arena

RTS-Arena requires a local StarCraft II installation.

1. Install StarCraft II following [SMAC](https://github.com/oxwhirl/smac) or [SMACv2](https://github.com/oxwhirl/smacv2).
2. Copy the `Self_Test` map directory in this repository to `$SC2PATH/Maps/Self_Test`.

### 4. Prepare Phys-3D

Phys-3D requires NVIDIA Isaac Sim 4.5.0 Standalone. Download it from the [official Isaac Sim page](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html), then set `ISAACSIM_ROOT`.

```shell
# Windows
set ISAACSIM_ROOT="D:\isaacsim"

# Linux
export ISAACSIM_ROOT=/home/user/isaac-sim-4.5.0
```

Install the OpenAI dependency into Isaac Sim's Python environment:

```shell
# Windows
%ISAACSIM_ROOT%\python.bat -m pip install openai==1.79.0

# Linux
$ISAACSIM_ROOT/python.sh -m pip install openai==1.79.0
```

## Evaluation

### Model Setup

Two model modes are currently supported:

- **Proprietary MLLM via OpenAI-compatible API**: edit `api_key` and `base_url` in `generate.py`, then set `--model` to the model name served by your API endpoint.
- **Random baseline**: set `--model random`.

Open-source models, custom model backends, and human baselines are planned but not included in the current code.

### Quick Start

Run Gridworld-2D:

```shell
conda activate sa_match
python inference.py --home test --env 2d --model gpt-4o --seed 42
```

Run RTS-Arena:

```shell
conda activate sa_match
python inference.py --home test --env sc2 --model gpt-4o --seed 42
```

Run Phys-3D:

```shell
# Windows
%ISAACSIM_ROOT%\python.bat inference.py --home test --env isaac --model gpt-4o --seed 42

# Linux
$ISAACSIM_ROOT/python.sh inference.py --home test --env isaac --model gpt-4o --seed 42
```

### Command-Line Arguments

`inference.py` is the main evaluation entry point.

| Argument | Default | Choices | Description |
| --- | --- | --- | --- |
| `--home` | `results` | Any path | Directory where timestamped evaluation outputs are saved |
| `--env` | `2d` | `example`, `2d`, `sc2`, `isaac` | Testbed to evaluate |
| `--seed` | `42` | Integer | Random seed for environment initialization and action mapping |
| `--model` | `random` | Any model name or `random` | VLM name for the OpenAI-compatible API, or the random baseline |
| `--difficulty` | `easy` | `easy`, `hard` | Environment difficulty; hard mode uses more challenging agent settings |
| `--max_steps` | `10` | Integer | Maximum number of L1 interaction steps |
| `--max_image_history` | `5` | Integer | Maximum number of past observations provided to the agent |
| `--confirm_times` | `3` | Integer | Number of L2 static confirmation queries |

Each run creates a timestamped directory under `--home`, including:

- `params.json`: environment, action-space, and evaluation parameters.
- `results.json`: L1/L2/L3 metrics and final action history.
- `records.json`: step-by-step interaction records.
- `obs/`: saved observations used during evaluation.
- `logs_env.txt` and `logs_agent.txt`: environment and agent logs.

## Repository Structure

```text
.
|-- inference.py       # Main L1/L2/L3 evaluation entry point
|-- agent.py           # Interactive agent wrapper and response parsing
|-- static.py          # Static agent used for L2/L3 evaluation
|-- generate.py        # OpenAI-compatible API generator and random baseline
|-- action.py          # Action and answer mapping utilities
|-- prompts.py         # Prompt templates and environment descriptions
|-- utils.py           # Shared image utilities
|-- envs/              # Environment implementations
|-- tasks/             # Environment/task configuration files
|-- download.py        # Asset downloader
`-- requirements.txt   # Python dependencies for 2D and RTS-Arena
```