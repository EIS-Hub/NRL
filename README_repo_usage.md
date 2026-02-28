# Neuromorphic RL: a user guide
---

This guide aims at guiding the reader at correctyl using the Neuromorphic Reinforcement Learning repository.

When used correctly, these are the possibile experiments that can be run here:
- RL Training with a customized Soft-Actor-Critic algorithm on MuJoCo tasks
- RL Training with PPO and TD3 implementation from StableBaselines3 on all gymnasium tasks
- Policy Distillation with customized policy (MLP, RNN, SNN) on MuJoCo tasks

Furthermore, this repo allows users to chose several tricks to reduce the hardware-cost/footprint of the chosen NN architectures:
- Static weight sparsity, compatible with gradient backpropagation
- Dynamic activation sparsity, compatible with gradient backpropagation
- Input sparsity activation - Differential Input Encoding
- Spiking Neural Networks, both recurrent and feed-forward architectures

All results produced in the repo are conveniently logged via WandB.

### Install the environment
You can install dependencies with either Conda (recommended) or pip.

#### Option A: Conda (recommended)
Create and activate the environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate nrl
```

If you already created it and updated dependencies:

```bash
conda env update -f environment.yml --prune
conda activate nrl
```

#### Option B: pip + venv
Create a virtual environment and install `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Notes
- MuJoCo environments (`HalfCheetah`, `Hopper`, `Ant`, etc.) are installed via `gymnasium[mujoco]`.
- If Weights & Biases logging is enabled in config, run `wandb login` once before training.
- Tested with Python 3.11 (as defined in `environment.yml`).

### Launching a training script
---

It is as simple as

```
python main.py
```

However, please fifrst configure the "basic_config.yaml" file to select the type of training you are interested in.

#### Basic Configuration and Curriculum
`configs/base_config.yaml` is the single entry point that decides what runs when you launch `python main.py`. In it you set the seed, GPU to use, `env_id` (e.g., `HalfCheetah-v5`, `Ant-v5`), and whether to log to Weights & Biases. The `curriculum` list toggles each phase: add/remove `teacher_learn`, `student_learn`, and `student_finetune` blocks to enable teacher training, distillation, and finetuning respectively (each block carries its own time steps, teacher checkpoint path, etc.). The base file also controls common env settings (`env_params`), video recording, and logger metadata. CLI flags (`--env_id`, `--student_type`, `--gpu_id`, `--seed`) override the corresponding keys at runtime.

<details>
<summary>Minimal base_config.yaml example</summary>

```yaml
seed: 1111
gpu_id: 0
student_type: mlp
env_id: "HalfCheetah-v5"

env_params:
  n_envs: 1
  input_normalization: true

logger:
  enable_wandb: false
  wandb_phase: curriculum
  wandb_project: mosaic_rl
  wandb_group: single_run
  wandb_mode: online

make_video: false
video_length: 400

curriculum:
  - teacher_learn:
      time_step_train: 250_000
      path_teacher: "logs_teacher"
      rl_algo_teacher: "sac"
      seed_teacher: 0
      reward_threshold_teacher: null
  - student_learn:
      epochs_train_student: 5
  - student_finetune:
      time_step_train: 100_000
      path_teacher: "logs_teacher"
      rl_algo_teacher: "sac"
      seed_teacher: 0
      reward_threshold_teacher: null
```
</details>

`curriculum` commands:
- `teacher_learn`: starts RL training of the teacher policy (custom SAC or SB3 PPO/TD3) on the chosen environment and logs to `logs_teacher/`.
- `student_learn`: triggers Policy Distillation using the trained teacher to supervise the student model defined by `student_type` and the matching student config.
- `student_finetune`: launches RL finetuning of the distilled student using the RL trainer, optionally reusing teacher checkpoints and normalization stats.

### Codebase structure
- `main.py`: Orchestrates the curriculum (teacher training, student distillation, finetuning) using the configs.
- `configs/`: `base_config.yaml` plus env-specific configs under `teacher/`, `student/`, `finetuning/`, and `sweeps/` for grid searches.
- `policy_rl_training/`: RL trainers for teacher and finetuning (custom SAC and SB3-based PPO/TD3 utilities).
- `policy_distillation/`: Student distillation loop and helpers for loading teacher checkpoints/datasets.
- `models/`: Implementations of MLP/RNN/SNN/MOSAIC policies and utilities (quantization, sparsity, input masking).
- `utils/`: Environment loading/normalization, logging, evaluation, video recording, and generic helpers. `logs*/`, `wandb/`, `videos/` store run artifacts and recordings.

### NN Model definition
Architectures live in `models/`. The model class used in a run is selected via `student_type` in `base_config.yaml` and the matching student config at `configs/student/<env>/<env>_<student_type>.yaml`. That file specifies `network_params.policy` and `policy_kwargs` (hidden sizes, layers, sparsity/quantization flags, RNN type, etc.), which are passed directly to the corresponding class in `models.ANN_models` or `models.SNN_models`. Action dimensionality is inferred from the chosen Gymnasium environment.

### Customization
Level 1 (no code): edit `configs/base_config.yaml` to pick the curriculum steps and logging/video options, then tune the env-specific files in `configs/student/`, `configs/teacher/`, and `configs/finetuning/` to set RL algo, hyperparameters, and architecture knobs. For sweeps, duplicate or adjust the templates under `configs/student/*/sweeps/` and run them via `main_sweep.py`.
Level 2 (extend code): add new architectures under `models/` and register them in `__dict_model__` inside `main.py`, or create custom trainers/algorithms in `policy_rl_training/` and route them through the config keys (e.g., new `rl_algo` option with matching `_params` and `_network_params` entries). This keeps new functionality pluggable via the existing config flow.
