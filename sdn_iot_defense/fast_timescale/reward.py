"""Reward shaping with controller coupling for SDN-IoT defense."""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class RewardPriorities(BaseModel):
    """Reward priorities from the policy constitution."""
    detection_weight: float = Field(default=1.0, ge=0.0)
    qos_weight: float = Field(default=0.5, ge=0.0)
    controller_health_weight: float = Field(default=0.8, ge=0.0)
    false_positive_penalty: float = Field(default=2.0, ge=0.0)
    false_negative_penalty: float = Field(default=3.0, ge=0.0)
    overload_penalty: float = Field(default=5.0, ge=0.0)


class RewardShaper:
    """
    Shapes rewards based on the policy constitution's reward priorities.
    
    Implements the multi-objective reward from Section III-C:
    R = w_det * R_detection + w_qos * R_qos + w_ctrl * R_controller
    """

    def __init__(self, priorities: Optional[RewardPriorities] = None):
        self.priorities = priorities or RewardPriorities()

    def compute_reward(
        self,
        action: str,
        is_malicious: bool,
        controller_utilization: float,
        rtt_inflation: float,
    ) -> float:
        """Compute shaped reward for a single action-flow pair."""
        reward = 0.0

        # Detection component
        if is_malicious:
            if action in ("block", "quarantine"):
                reward += self.priorities.detection_weight * 2.0
            elif action == "rate_limit":
                reward += self.priorities.detection_weight * 1.0
            elif action == "allow":
                reward -= self.priorities.false_negative_penalty
        else:
            if action == "block":
                reward -= self.priorities.false_positive_penalty
            elif action == "quarantine":
                reward -= self.priorities.false_positive_penalty * 0.5
            elif action == "allow":
                reward += self.priorities.qos_weight * 0.5

        # Controller health component
        reward -= self.priorities.controller_health_weight * controller_utilization * 0.5
        if controller_utilization > 0.9:
            reward -= self.priorities.overload_penalty

        # QoS component
        if rtt_inflation > 0.1:
            reward -= self.priorities.qos_weight * rtt_inflation

        return reward

    def update_priorities(self, new_priorities: RewardPriorities):
        """Update priorities from governance engine."""
        self.priorities = new_priorities
