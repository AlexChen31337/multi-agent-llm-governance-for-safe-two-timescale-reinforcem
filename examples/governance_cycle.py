"""Example: Policy governance cycle — showing how the constitution evolves."""

from sdn_iot_defense.config import Config
from sdn_iot_defense.environment.sdn_env import SDNIoTEnv
from sdn_iot_defense.fast_timescale.ppo_agent import PPOAgent
from sdn_iot_defense.slow_timescale.governance_engine import GovernanceEngine

config = Config(num_switches=4, seed=42)

# Initialize
env = SDNIoTEnv(config)
agents = {f"switch_{i}": PPOAgent(config, i) for i in range(config.num_switches)}
governance = GovernanceEngine(config)

print("=== Initial Constitution ===")
print(governance.constitution.to_json())
print()

# Run a few episodes to generate metrics
print("Running warm-up episodes...")
for ep in range(20):
    states = env.reset()
    for step in range(100):
        actions = {}
        for switch_id, agent in agents.items():
            sid = int(switch_id.split("_")[1])
            mask = env.get_action_mask(sid)
            actions[switch_id] = agent.act(states[switch_id], mask)
        result = env.step(actions)
        for switch_id, agent in agents.items():
            agent.remember(
                states[switch_id], actions[switch_id],
                result.rewards[switch_id], result.observations[switch_id],
                result.dones[switch_id], env.get_action_mask(int(switch_id.split("_")[1])),
            )
        states = result.observations
    for agent in agents.values():
        agent.update()

metrics = env.get_metrics()
print(f"Warm-up metrics: Macro-F1={metrics['macro_f1']:.3f}, Ctrl={metrics['controller_utilization']:.1%}")
print()

# Run governance cycles
print("=== Governance Evolution ===")
for cycle in range(5):
    delta = governance.evolve(metrics)
    if delta:
        applied = governance.apply(delta, agents)
        status = "✓ APPLIED" if applied else "✗ REJECTED"
        print(f"Cycle {cycle+1}: {status} — {delta.rationale}")
    else:
        print(f"Cycle {cycle+1}: No changes proposed")

print()
print(f"=== Final Constitution (v{governance.constitution.version}) ===")
print(governance.constitution.to_json())
