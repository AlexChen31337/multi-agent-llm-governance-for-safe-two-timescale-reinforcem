"""Basic training example for the two-timescale SDN-IoT defense system."""

from sdn_iot_defense.config import Config
from sdn_iot_defense.train import train

# Configure for a quick training run
config = Config(
    num_episodes=50,
    max_steps_per_episode=100,
    governance_interval=10,
    num_switches=4,
    ppo_hidden_dim=64,
    rollout_length=64,
    seed=42,
)

print("Starting basic training...")
print(f"  Episodes: {config.num_episodes}")
print(f"  Switches: {config.num_switches}")
print(f"  Steps/episode: {config.max_steps_per_episode}")
print(f"  Governance every {config.governance_interval} episodes")
print()

results = train(config)

print("\nTraining complete!")
print(f"  Macro-F1:      {results.get('macro_f1_mean', 0):.3f}")
print(f"  Accuracy:       {results.get('accuracy_mean', 0):.3f}")
print(f"  Ctrl Util:      {results.get('controller_utilization_mean', 0):.1%}")
print(f"  RTT Inflation:  {results.get('rtt_inflation_mean', 0):.3f}")
