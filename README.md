# Multi-Agent LLM Governance for Safe Two-Timescale Reinforcement Learning in SDN-IoT Defense

Implementation of the paper: **[arXiv 2604.01127](https://arxiv.org/abs/2604.01127)** — *Multi-Agent LLM Governance for Safe Two-Timescale Reinforcement Learning in SDN-IoT Defense*

## Overview

This framework implements a **self-reflective two-timescale SDN-IoT defense system** that separates fast mitigation from slow policy governance:

- **Fast Timescale**: Per-switch PPO agents perform controller-aware mitigation under safety constraints and action masking
- **Slow Timescale**: A multi-agent LLM governance engine generates machine-parsable updates to the global policy constitution Π

### Key Results (from paper)
| Metric | Improvement |
|--------|-------------|
| Macro-F1 over PPO | +9.1% |
| Macro-F1 over static baselines | +15.4% |
| Worst-case degradation reduction | -36.8% |
| Controller backlog peak reduction | -42.7% |
| RTT p95 inflation | <5.8% under high-intensity attacks |
| Catastrophic overload | 11.6% → 2.3% |

## Architecture

```
┌─────────────────────────────────────────────────┐
│              LLM Governance Engine               │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ Evaluator│ │ Proposer │ │   Validator       │ │
│  │  Agent   │ │  Agent   │ │   Agent           │ │
│  └────┬─────┘ └────┬─────┘ └────────┬─────────┘ │
│       │             │                │           │
│       └─────────────┴────────────────┘           │
│                     │ ΔΠ                         │
├─────────────────────┼───────────────────────────-┤
│              Policy Constitution Π               │
├─────────────────────┼───────────────────────────-┤
│              Fast Timescale (PPO)                │
│  ┌──────┐  ┌──────┐  ┌──────┐  ┌──────┐        │
│  │Switch│  │Switch│  │Switch│  │Switch│  ...    │
│  │Agent │  │Agent │  │Agent │  │Agent │         │
│  │ dpid1│  │ dpid2│  │ dpid3│  │ dpid4│         │
│  └──────┘  └──────┘  └──────┘  └──────┘        │
│       ↕         ↕         ↕         ↕            │
│  ┌──────────────────────────────────────────┐    │
│  │           SDN Controller (RYU)            │    │
│  └──────────────────────────────────────────┘    │
└─────────────────────────────────────────────────-┘
```

## Project Structure

```
├── sdn_iot_defense/
│   ├── __init__.py
│   ├── config.py                # Configuration and hyperparameters
│   ├── environment/
│   │   ├── __init__.py
│   │   ├── sdn_env.py           # SDN-IoT simulation environment
│   │   ├── traffic_generator.py # Heterogeneous IoT traffic generator
│   │   └── controller_model.py  # Controller queue/workload model
│   ├── fast_timescale/
│   │   ├── __init__.py
│   │   ├── ppo_agent.py         # Per-switch PPO agent with action masking
│   │   ├── safety_layer.py      # Safety constraints and action masking
│   │   └── reward.py            # Reward function with controller coupling
│   ├── slow_timescale/
│   │   ├── __init__.py
│   │   ├── constitution.py      # Policy constitution Π
│   │   ├── governance_engine.py # Multi-agent LLM governance
│   │   ├── evaluator.py         # Evaluator agent
│   │   ├── proposer.py          # Proposer agent
│   │   └── validator.py         # Validator agent with stress testing
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── metrics.py           # Performance metrics (Macro-F1, RTT, etc.)
│   │   └── logger.py            # Logging utilities
│   └── train.py                 # Main training loop
├── examples/
│   ├── basic_training.py        # Basic training example
│   ├── governance_cycle.py      # Policy governance cycle example
│   └── stress_test.py           # Adversarial stress testing
├── tests/
│   ├── test_environment.py
│   ├── test_ppo_agent.py
│   ├── test_safety_layer.py
│   ├── test_governance.py
│   └── test_constitution.py
├── pyproject.toml
└── README.md
```

## Installation

```bash
# Clone
git clone https://github.com/AlexChen31337/multi-agent-llm-governance-for-safe-two-timescale-reinforcem.git
cd multi-agent-llm-governance-for-safe-two-timescale-reinforcem

# Install with uv
uv pip install -e .

# Or with pip
pip install -e .
```

## Quick Start

```python
from sdn_iot_defense.config import Config
from sdn_iot_defense.environment.sdn_env import SDNIoTEnv
from sdn_iot_defense.fast_timescale.ppo_agent import PPOAgent
from sdn_iot_defense.slow_timescale.governance_engine import GovernanceEngine

# Initialize environment and agents
config = Config()
env = SDNIoTEnv(config)
agents = {f"switch_{i}": PPOAgent(config) for i in range(config.num_switches)}
governance = GovernanceEngine(config)

# Training loop with periodic governance
for episode in range(config.num_episodes):
    states = env.reset()
    done = False

    while not done:
        actions = {}
        for switch_id, agent in agents.items():
            actions[switch_id] = agent.act(states[switch_id])

        next_states, rewards, done, info = env.step(actions)

        for switch_id, agent in agents.items():
            agent.remember(states[switch_id], actions[switch_id],
                          rewards[switch_id], next_states[switch_id], done)
            agent.update()

        states = next_states

    # Slow timescale: governance cycle
    if episode % config.governance_interval == 0:
        metrics = env.get_metrics()
        delta_pi = governance.evolve(metrics)
        if delta_pi:
            governance.apply(delta_pi, agents)
```

## Key Concepts

### Policy Constitution (Π)
A machine-parsable document encoding:
- **Admissible actions** per traffic class
- **Safety thresholds** (max flow rules, queue depth limits)
- **Reward priorities** (detection vs. QoS tradeoff)

### Action Masking
PPO agents receive a mask of valid actions based on current:
- Controller queue depth
- Flow table occupancy
- Safety constraints from constitution

### Non-Regression Guarantees
Governance updates (ΔΠ) are deployed only after:
1. Stress testing against adversarial traffic profiles
2. Non-regression check on key metrics
3. Safety constraint validation

## Citation

```bibtex
@article{jamsidi2026multiagent,
  title={Multi-Agent LLM Governance for Safe Two-Timescale Reinforcement Learning in SDN-IoT Defense},
  author={Jamshidi, Saeid},
  journal={arXiv preprint arXiv:2604.01127},
  year={2026}
}
```

## License

MIT
