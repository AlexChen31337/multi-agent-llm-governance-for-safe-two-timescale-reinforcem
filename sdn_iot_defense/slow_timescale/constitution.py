"""Policy constitution Π — the machine-parsable governance document."""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
from enum import Enum
import json
import copy


class ActionPolicy(BaseModel):
    """Action policy for a traffic class."""
    traffic_class: str
    admissible_actions: List[str] = Field(default_factory=lambda: [
        "allow", "rate_limit", "quarantine", "block", "mirror"
    ])
    default_action: str = "allow"
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class SafetyThresholds(BaseModel):
    """Safety thresholds encoded in the constitution."""
    max_controller_queue_pct: float = Field(default=0.8, ge=0.0, le=1.0)
    max_flow_table_pct: float = Field(default=0.9, ge=0.0, le=1.0)
    max_rtt_inflation_pct: float = Field(default=0.15, ge=0.0)
    max_backlog_peak_pct: float = Field(default=0.95, ge=0.0, le=1.0)
    aggressive_masking: bool = True


class RewardPriorities(BaseModel):
    """Reward priorities encoded in the constitution."""
    detection_weight: float = Field(default=1.0, ge=0.0)
    qos_weight: float = Field(default=0.5, ge=0.0)
    controller_health_weight: float = Field(default=0.8, ge=0.0)
    false_positive_penalty: float = Field(default=2.0, ge=0.0)
    false_negative_penalty: float = Field(default=3.0, ge=0.0)
    overload_penalty: float = Field(default=5.0, ge=0.0)


class ConstitutionDelta(BaseModel):
    """
    A proposed change (ΔΠ) to the policy constitution.
    
    Contains only the fields that should be updated.
    Must pass validation before being applied.
    """
    delta_id: str = ""
    rationale: str = ""
    action_policy_changes: Optional[Dict[str, ActionPolicy]] = None
    safety_threshold_changes: Optional[Dict[str, float]] = None
    reward_priority_changes: Optional[Dict[str, float]] = None
    proposed_by: str = ""
    validated: bool = False
    stress_test_passed: bool = False
    non_regression_passed: bool = False
    version: int = 0

    @property
    def is_empty(self) -> bool:
        return (
            self.action_policy_changes is None
            and self.safety_threshold_changes is None
            and self.reward_priority_changes is None
        )


class PolicyConstitution:
    """
    The global policy constitution Π.
    
    A machine-parsable document that encodes:
    1. Admissible actions per traffic class
    2. Safety thresholds (controller queue, flow table, RTT)
    3. Reward priorities (detection vs QoS tradeoff)
    
    The constitution evolves through governance cycles (ΔΠ updates)
    without requiring RL agent retraining.
    """

    def __init__(self):
        self.version = 1
        self.action_policies: Dict[str, ActionPolicy] = {
            "benign": ActionPolicy(
                traffic_class="benign",
                admissible_actions=["allow", "rate_limit", "mirror"],
                default_action="allow",
            ),
            "ddos_syn_flood": ActionPolicy(
                traffic_class="ddos_syn_flood",
                admissible_actions=["block", "quarantine", "rate_limit"],
                default_action="block",
                confidence_threshold=0.3,
            ),
            "ddos_udp_flood": ActionPolicy(
                traffic_class="ddos_udp_flood",
                admissible_actions=["block", "quarantine", "rate_limit"],
                default_action="block",
                confidence_threshold=0.3,
            ),
            "port_scan": ActionPolicy(
                traffic_class="port_scan",
                admissible_actions=["rate_limit", "quarantine", "block"],
                default_action="rate_limit",
            ),
            "dns_amplification": ActionPolicy(
                traffic_class="dns_amplification",
                admissible_actions=["block", "rate_limit"],
                default_action="block",
                confidence_threshold=0.4,
            ),
            "slowloris": ActionPolicy(
                traffic_class="slowloris",
                admissible_actions=["block", "quarantine", "rate_limit"],
                default_action="quarantine",
            ),
        }
        self.safety_thresholds = SafetyThresholds()
        self.reward_priorities = RewardPriorities()
        self.history: List[ConstitutionDelta] = []

    def apply_delta(self, delta: ConstitutionDelta) -> bool:
        """
        Apply a validated ΔΠ to the constitution.
        
        Returns True if applied successfully.
        """
        if not delta.validated or not delta.stress_test_passed or not delta.non_regression_passed:
            return False

        # Apply action policy changes
        if delta.action_policy_changes:
            for tc, policy in delta.action_policy_changes.items():
                self.action_policies[tc] = policy

        # Apply safety threshold changes
        if delta.safety_threshold_changes:
            for key, value in delta.safety_threshold_changes.items():
                if hasattr(self.safety_thresholds, key):
                    setattr(self.safety_thresholds, key, value)

        # Apply reward priority changes
        if delta.reward_priority_changes:
            for key, value in delta.reward_priority_changes.items():
                if hasattr(self.reward_priorities, key):
                    setattr(self.reward_priorities, key, value)

        self.version += 1
        delta.version = self.version
        self.history.append(delta)
        return True

    def get_allowed_actions(self, traffic_class: str) -> List[str]:
        """Get allowed actions for a traffic class."""
        policy = self.action_policies.get(traffic_class)
        if policy:
            return policy.admissible_actions
        # Default: all actions
        return ["allow", "rate_limit", "quarantine", "block", "mirror"]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize constitution to dict."""
        return {
            "version": self.version,
            "action_policies": {
                k: v.model_dump() for k, v in self.action_policies.items()
            },
            "safety_thresholds": self.safety_thresholds.model_dump(),
            "reward_priorities": self.reward_priorities.model_dump(),
            "history_count": len(self.history),
        }

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def snapshot(self) -> "PolicyConstitution":
        """Create a deep copy for comparison."""
        return copy.deepcopy(self)
