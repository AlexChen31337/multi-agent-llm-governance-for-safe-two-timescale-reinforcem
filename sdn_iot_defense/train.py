"""Main training loop for the two-timescale SDN-IoT defense system."""

from typing import Dict, Optional
import numpy as np

from .config import Config
from .environment.sdn_env import SDNIoTEnv
from .fast_timescale.ppo_agent import PPOAgent
from .slow_timescale.governance_engine import GovernanceEngine
from .utils.metrics import MetricsTracker
from .utils.logger import TrainingLogger


def train(config: Optional[Config] = None) -> Dict[str, float]:
    """
    Run the full two-timescale training loop.
    
    Fast timescale: Per-switch PPO agents learn mitigation policies.
    Slow timescale: Governance engine evolves the policy constitution.
    
    Returns:
        Final metrics after training.
    """
    config = config or Config()
    
    # Initialize
    env = SDNIoTEnv(config)
    agents = {
        f"switch_{i}": PPOAgent(config, switch_id=i)
        for i in range(config.num_switches)
    }
    governance = GovernanceEngine(config)
    tracker = MetricsTracker(window=config.metrics_window)
    logger = TrainingLogger()
    
    baseline_metrics = None
    
    for episode in range(config.num_episodes):
        # Fast timescale: collect episode
        states = env.reset()
        episode_rewards = {k: 0.0 for k in agents}
        
        for step in range(config.max_steps_per_episode):
            # Select actions with safety masking
            actions = {}
            for switch_id, agent in agents.items():
                sid = int(switch_id.split("_")[1])
                mask = env.get_action_mask(sid)
                action = agent.act(states[switch_id], action_mask=mask)
                actions[switch_id] = action
            
            # Step environment
            result = env.step(actions)
            
            # Store transitions
            for switch_id, agent in agents.items():
                sid = int(switch_id.split("_")[1])
                mask = env.get_action_mask(sid)
                agent.remember(
                    states[switch_id],
                    actions[switch_id],
                    result.rewards[switch_id],
                    result.observations[switch_id],
                    result.dones[switch_id],
                    mask,
                )
                episode_rewards[switch_id] += result.rewards[switch_id]
            
            states = result.observations
            
            if all(result.dones.values()):
                break
        
        # Update PPO agents
        for agent in agents.values():
            agent.update()
        
        # Record metrics
        metrics = env.get_metrics()
        metrics["avg_reward"] = np.mean(list(episode_rewards.values()))
        tracker.add(metrics)
        
        if baseline_metrics is None:
            baseline_metrics = metrics.copy()
        
        # Logging
        if episode % config.log_interval == 0:
            logger.log_episode(episode, metrics)
        
        # Slow timescale: governance cycle
        if episode > 0 and episode % config.governance_interval == 0:
            rolling_metrics = {
                k: tracker.get_rolling(k)
                for k in ["macro_f1", "controller_utilization", "rtt_inflation",
                          "accuracy", "catastrophic_overload_pct"]
            }
            delta = governance.evolve(rolling_metrics, baseline_metrics)
            
            if delta is not None:
                applied = governance.apply(delta, agents)
                logger.log_governance(
                    governance.cycle_count, applied, delta.rationale
                )
            else:
                logger.log_governance(governance.cycle_count, False, "No changes proposed")
    
    # Final metrics
    final = tracker.get_summary()
    logger.log_episode(config.num_episodes - 1, metrics)
    
    return final


if __name__ == "__main__":
    config = Config(num_episodes=100, governance_interval=20)
    results = train(config)
    print("Training complete!")
    print(f"Final Macro-F1: {results.get('macro_f1_mean', 0):.3f}")
