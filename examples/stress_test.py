"""Example: Adversarial stress testing against the defense system."""

from sdn_iot_defense.config import Config
from sdn_iot_defense.environment.sdn_env import SDNIoTEnv
from sdn_iot_defense.environment.traffic_generator import TrafficGenerator
from sdn_iot_defense.fast_timescale.ppo_agent import PPOAgent
from sdn_iot_defense.slow_timescale.governance_engine import GovernanceEngine
import numpy as np

config = Config(num_switches=8, seed=42)

# Initialize
env = SDNIoTEnv(config)
agents = {f"switch_{i}": PPOAgent(config, i) for i in range(config.num_switches)}
governance = GovernanceEngine(config)

# Phase 1: Train under normal conditions
print("Phase 1: Training under normal conditions...")
for ep in range(30):
    states = env.reset()
    for step in range(100):
        actions = {}
        for switch_id, agent in agents.items():
            sid = int(switch_id.split("_")[1])
            mask = env.get_action_mask(sid)
            actions[switch_id] = agent.act(states[switch_id], mask)
        result = env.step(actions)
        for switch_id, agent in agents.items():
            sid = int(switch_id.split("_")[1])
            agent.remember(
                states[switch_id], actions[switch_id],
                result.rewards[switch_id], result.observations[switch_id],
                result.dones[switch_id], env.get_action_mask(sid),
            )
        states = result.observations
    for agent in agents.values():
        agent.update()
    
    if ep % 10 == 0:
        metrics = env.get_metrics()
        print(f"  Ep {ep}: F1={metrics['macro_f1']:.3f} Ctrl={metrics['controller_utilization']:.1%}")

# Apply governance
metrics = env.get_metrics()
delta = governance.evolve(metrics)
if delta:
    governance.apply(delta, agents)
    print(f"  Constitution updated to v{governance.constitution.version}")

# Phase 2: Stress test
print("\nPhase 2: Adversarial stress test...")
stress_metrics = []
for ep in range(20):
    # Use stress mode (high intensity attacks)
    env.traffic_gen.attack_intensity = 0.8  # 80% attack traffic
    states = env.reset()
    
    for step in range(200):
        actions = {}
        for switch_id, agent in agents.items():
            sid = int(switch_id.split("_")[1])
            mask = env.get_action_mask(sid)
            actions[switch_id] = agent.act(states[switch_id], mask, deterministic=True)
        result = env.step(actions)
        states = result.observations
    
    m = env.get_metrics()
    stress_metrics.append(m)
    if ep % 5 == 0:
        print(f"  Stress ep {ep}: F1={m['macro_f1']:.3f} "
              f"Ctrl={m['controller_utilization']:.1%} "
              f"Overload={m['catastrophic_overload_pct']:.1%}")

# Summary
print("\n=== Stress Test Summary ===")
print(f"Avg Macro-F1:          {np.mean([m['macro_f1'] for m in stress_metrics]):.3f}")
print(f"Worst Macro-F1:        {np.min([m['macro_f1'] for m in stress_metrics]):.3f}")
print(f"Avg Ctrl Util:         {np.mean([m['controller_utilization'] for m in stress_metrics]):.1%}")
print(f"Peak Ctrl Util:        {np.max([m['controller_utilization'] for m in stress_metrics]):.1%}")
print(f"Avg RTT Inflation:     {np.mean([m['rtt_inflation'] for m in stress_metrics]):.3f}")
print(f"Avg Overload Rate:     {np.mean([m['catastrophic_overload_pct'] for m in stress_metrics]):.1%}")
print(f"Peak Backlog:          {np.max([m['backlog_peak'] for m in stress_metrics])}")
