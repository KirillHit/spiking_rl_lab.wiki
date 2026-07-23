# SpikingRL Lab

SpikingRL Lab is an experimental and extensible framework for reinforcement learning with configurable artificial and spiking policy networks. Algorithms, environment backends, policies, and network nodes are selected through typed registries and Hydra configuration rather than being fixed in the experiment runner. The project combines [Gymnasium](https://gymnasium.farama.org/) environments, [skrl](https://skrl.readthedocs.io/) training loops, PyTorch and [Norse](https://norse.github.io/norse/) neurons, Hydra configuration, and MLflow experiment tracking.

The initial set of implementations provides:

- a REINFORCE agent for discrete and continuous action spaces
- feed-forward and stateful node-based policy networks
- standard PyTorch layers and Norse LIF/LI nodes
- parallel Gymnasium environments through skrl
- reproducible Hydra configurations, checkpoints, and MLflow metadata.

> [!WARNING]
> The project is under active development.

## Where to start

| Page                                                           | Use it to                                                                     |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| [Getting started](Getting-Started)                             | Install the project, run training, evaluate a checkpoint, and inspect results |
| [Project architecture](Project-Architecture)                   | Understand execution, packages, registries, and state                         |
| [Configuration and experiments](Configuration-and-Experiments) | Compose configs and retain experiments                                        |
| [Algorithms](Algorithms)                                       | Open per-algorithm notes with equations and spiking-network details           |
| [Development](Development)                                     | Add components, follow project conventions, and run quality checks            |

For the shortest installation and launch instructions, see the repository [README](https://github.com/KirillHit/spiking_rl_lab#readme).
