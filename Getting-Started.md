# Getting started

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)

Clone the repository and install the locked environment:

```bash
git clone https://github.com/KirillHit/spiking_rl_lab.git
cd spiking_rl_lab
uv sync
```

## Run an experiment

Select one of the complete configurations under `configs/experiment/`:

```bash
uv run spiking-rl-lab experiment=ppo_pendulum_snn
```

Pass Hydra overrides on the command line to change individual values:

```bash
uv run spiking-rl-lab \
  experiment=ppo_pendulum_snn \
  agent.params.device=cpu \
  runner.seed=7 \
  trainer.params.timesteps=50000
```

## Evaluate a checkpoint

Training automatically evaluates `checkpoints/best_agent.pt` when skrl produced that file. To evaluate a checkpoint explicitly, reuse the configuration that created it:

```bash
uv run spiking-rl-lab \
  experiment=ppo_pendulum_snn \
  runner.mode=evaluate \
  runner.checkpoint_path=/absolute/path/to/best_agent.pt \
  agent.params.device=cpu
```

Evaluation uses `trainer.eval_timesteps` and deterministic policy actions: the categorical mode for discrete actions and the Gaussian mean for continuous actions.

## Demonstrate a checkpoint

Run a checkpoint continuously in one rendered environment:

```bash
uv run spiking-rl-lab \
  experiment=ppo_ant_snn \
  runner.mode=demo \
  runner.checkpoint_path=/absolute/path/to/best_agent.pt \
  runner.demo_fps=20
```

Demo mode forces `env.params.n_envs=1` and `env.params.render=true`. It advances at
`runner.demo_fps` frames per second and runs until you press `Ctrl+C`, then closes the
environment without training or saving checkpoints. The default is 20 FPS.

## Find outputs

Hydra creates one directory per run:

```text
runs/<experiment_name>/<environment_id>/<timestamp>_<agent>/
├── .hydra/config.yaml
├── checkpoints/
├── hardware.json
├── run.log
└── run_metadata.json
```

Some files appear only when the corresponding stage completes. The composed Hydra config, Git commit and uncommitted diff, hardware information, metrics, logs, and best checkpoint are also sent to MLflow when available.

DagsHub is used by default. Override its repository through:

```bash
export DAGSHUB_REPO_OWNER=<owner>
export DAGSHUB_REPO_NAME=<repository>
```

If DagsHub cannot be reached, tracking falls back to `experiments/mlflow.db`. Open it with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db
```
