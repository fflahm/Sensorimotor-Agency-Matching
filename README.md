# Evaluating MLLM Self-Awareness via Sensorimotor Agency Matching

<p align="center">
   <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">🌐 Project Page (TBD)</a> | <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">🤗 Data (TBD)</a> | <a href="https://github.com/fflahm/Sensorimotor-Agency-Matching" target="_blank">📃 Paper (TBD)</a>
</p>

<div style="width: 100%; text-align: center; margin:auto;">
    <img style="width:100%" src="teasers/figure_2.png">
</div>

## Tested Environments

This repository has been tested and verified to work correctly on the following configurations:

### Windows
- OS: Windows 11
- GPU: NVIDIA GeForce RTX 3080 Laptop
- CUDA: 12.4

### Linux
- OS: Ubuntu 20.04
- GPU: NVIDIA GeForce RTX 5090
- CUDA: 12.8

## Installation

### For Testbeds Gridworld-2D and RTS-Arena
Run:
```shell
conda create -n sa_match python=3.10
conda activate sa_match
pip install -r requirements.txt
```

Extra procedures for RTS-Arena:
1. For Installing StarCraft II game, see [SMAC](https://github.com/oxwhirl/smac) or [SMACv2](https://github.com/oxwhirl/smacv2).
2. Copy the `Self_Test` directory in this repository to path `$SC2PATH/Maps/Self_Test`.

### For Testbed Phys-3D
Download and unzip NVIDIA Isaac Sim 4.5.0 (Standalone) from the [official download page](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html), choosing the link corresponding to your operating system.

Then set the environment variable `ISAACSIM_ROOT`, for example: `set ISAACSIM_ROOT="D:\isaacsim"` (Windows) or `export ISAACSIM_ROOT=/home/user/isaac-sim-4.5.0` (Linux).

Run:
```shell
# Windows
%ISAACSIM_ROOT%\python.bat -m pip install openai==1.79.0

# Linux
$ISAACSIM_ROOT/python.sh -m pip install openai==1.79.0
```

### Download Assets
Run:
```shell
pip install huggingface_hub
python download.py
```
The necessary assets will be downloaded to the `assets` directory.

## Evaluation

### Model Type

- **Proprietary**: To evaluate proprietary MLLMs with `OpenAI` client, you need to edit your own `api_key` and `base_url` in `agent.py`.
- Open-source(TBD)
- Your own model(TBD)
- Human baseline(TBD)
- **Random baseline**: Set `--model random`.

### Gridworld-2D
```shell
conda activate sa_match
python inference.py --home test --env 2d --model gpt-4o --seed 42
```

### RTS-Arena
```shell
conda activate sa_match
python inference.py --home test --env sc2 --model gpt-4o --seed 42
```

### Phys-3D
```shell
# Windows
%ISAACSIM_ROOT%\python.bat  inference.py --home test --env isaac --model gpt-4o --seed 42

# Linux
$ISAACSIM_ROOT/python.sh  inference.py --home test --env isaac --model gpt-4o --seed 42
```