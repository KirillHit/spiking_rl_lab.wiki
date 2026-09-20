# Configuration and experiments

Hydra composes the typed root configuration with one complete experiment under
`src/spiking_rl_lab/configs/experiment/`.

## Experiment configurations

Each file in `experiment/` is a self-contained, reproducible setup. It defines the environment,
agent and networks, runner, trainer, and any Optuna settings that differ from the typed defaults.
Add a new file there when a complete setup must be retained.

## Override rules

Select an experiment explicitly:

```bash
uv run spiking-rl-lab experiment=ppo_pendulum_snn
```

Override a leaf with its full dotted path:

```bash
uv run spiking-rl-lab \
  experiment=ppo_pendulum_snn \
  env.params.n_envs=8 \
  agent.params.rollouts=128 \
  trainer.params.timesteps=100000
```

Select an experiment first, then add machine-specific or temporary overrides:

```bash
uv run spiking-rl-lab \
  experiment=ppo_pendulum_snn \
  agent.params.device=cpu \
  runner.seed=7
```

Use `--cfg job` to verify composition before a long run.

## Root configuration

The typed `BaseConfig` has five sections:

- `env`: registered backend plus backend parameters
- `agent`: registered algorithm plus all algorithm, network, and policy parameters
- `runner`: execution mode, reproducibility, output, checkpoint, and tracking
- `trainer`: trainer selection and skrl trainer parameters
- `optuna`: planned optimization settings.

Unknown or missing constructor parameters are rejected when a configured component is built.

## Network and policy configuration

A policy network is an ordered list of registered nodes:

```yaml
policy_network:
  nodes:
    - name: linear
      params:
        out_features: 64
    - name: torch_activation
      params:
        activation: relu
    - name: linear
      params:
        out_features: 2
```

The last dimension must equal `flatdim(action_space)`. For CartPole that is two categorical logits. A minimal spiking hidden layer can be expressed as:

```yaml
policy_network:
  nodes:
    - name: linear
      params:
        out_features: 64
    - name: lif
      params: {}
    - name: linear
      params:
        out_features: 2
policy:
  name: categorical
  params: {}
```

Available standard activations are `relu`, `silu`, `sigmoid`, and `tanh`. See [Algorithms](Algorithms) for policy/action-space compatibility and spiking state behavior.

## Environments

The Gymnasium backend accepts:

```yaml
name: gymnasium
params:
  id: CartPole-v1
  n_envs: 4
  render: false
```

`n_envs: 1` creates a normal Gymnasium environment. Higher values create a synchronous vector environment. The result is wrapped for skrl in both cases.

Environment settings live inside each complete experiment so that the policy type and network
output size stay compatible with its action space.

## Runner modes

| Mode       | Status          | Behavior                                                          |
| ---------- | --------------- | ----------------------------------------------------------------- |
| `train`    | Implemented     | Train, log artifacts, and evaluate the best checkpoint if present |
| `evaluate` | Implemented     | Load an optional checkpoint and run for `eval_timesteps`          |
| `demo`     | Implemented     | Render one environment continuously using a required checkpoint   |
| `optimize` | Not implemented | Currently raises `NotImplementedError`                            |

`trainer.use_parallel` selects skrl's `ParallelTrainer`. Otherwise the project uses `SequentialTrainer`.

## Reproducibility checklist

For results that must be repeatable:

1. add a complete file under `configs/experiment/`
2. set `runner.deterministic: true` and retain the seed
3. keep environment count, policy, network, and preprocessing unchanged
4. retain `uv.lock`
5. record the Git commit and any working-tree diff
6. use the composed `.hydra/config.yaml` when loading a checkpoint.

The runner automates items 5 and 6 for normal training runs.

> [!NOTE]
> `runner.deterministic: true` does not guarantee identical training runs across hardware,
> CPU/CUDA devices, or dependency versions, even with the same seed. Random sampling on
> CPU and CUDA can differ, and small floating-point differences can accumulate into
> different policy updates and environment trajectories. For exact replay, keep the
> hardware and software environment fixed. To compare learning quality across devices
> or configurations, use the same set of multiple seeds and compare the distribution
> of evaluation returns rather than a single training curve.
