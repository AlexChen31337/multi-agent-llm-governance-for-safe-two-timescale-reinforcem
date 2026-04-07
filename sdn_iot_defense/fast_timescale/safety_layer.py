"""Safety constraints and action masking for controller-aware mitigation."""

import numpy as np
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class SafetyThresholds(BaseModel):
    """Safety thresholds from the policy constitution."""
    max_controller_queue_pct: float = Field(default=0.8, ge=0.0, le=1.0)
    max_flow_table_pct: float = Field(default=0.9, ge=0.0, le=1.0)
    max_rtt_inflation_pct: float = Field(default=0.15, ge=0.0)
    max_backlog_peak_pct: float = Field(default=0.95, ge=0.0, le=1.0)
    aggressive_masking: bool = True
    allowed_actions: List[str] = Field(default_factory=lambda: [
        "allow", "rate_limit", "quarantine", "block", "mirror"
    ])


class SafetyLayer:
    """
    Implements the safety constraint layer from Section III-B of the paper.
    
    Generates action masks based on:
    1. Current controller state (queue depth, processing delay)
    2. Policy constitution thresholds
    3. Per-switch flow table status
    
    Action masking ensures agents cannot take actions that would:
    - Overload the controller
    - Exceed flow table capacity
    - Violate QoS guarantees
    """

    # Action costs (controller resource impact)
    ACTION_COSTS = {
        "allow": 0.0,
        "rate_limit": 1.0,
        "quarantine": 1.0,
        "block": 1.0,
        "mirror": 2.0,
    }

    ACTIONS = ["allow", "rate_limit", "quarantine", "block", "mirror"]

    def __init__(self, thresholds: Optional[SafetyThresholds] = None):
        self.thresholds = thresholds or SafetyThresholds()

    def get_mask(
        self,
        controller_queue_pct: float,
        flow_table_pct: float,
        rtt_inflation: float,
        backlog_peak_pct: float,
    ) -> np.ndarray:
        """
        Generate action mask (True = allowed, False = masked).
        
        Args:
            controller_queue_pct: Current controller queue utilization [0,1]
            flow_table_pct: Current flow table utilization [0,1]
            rtt_inflation: Current RTT inflation ratio
            backlog_peak_pct: Peak backlog as fraction of capacity
            
        Returns:
            Boolean mask of shape (num_actions,)
        """
        mask = np.ones(len(self.ACTIONS), dtype=bool)

        # Filter by allowed actions from constitution
        for i, action in enumerate(self.ACTIONS):
            if action not in self.thresholds.allowed_actions:
                mask[i] = False

        # Controller pressure: mask high-cost actions
        if controller_queue_pct > self.thresholds.max_controller_queue_pct:
            for i, action in enumerate(self.ACTIONS):
                if self.ACTION_COSTS[action] > 1.0:
                    mask[i] = False
            if self.thresholds.aggressive_masking and controller_queue_pct > 0.9:
                for i, action in enumerate(self.ACTIONS):
                    if self.ACTION_COSTS[action] >= 1.0:
                        mask[i] = False

        # Flow table pressure
        if flow_table_pct > self.thresholds.max_flow_table_pct:
            # Mask actions that add flows
            mask[self.ACTIONS.index("mirror")] = False
            mask[self.ACTIONS.index("quarantine")] = False

        # RTT inflation pressure
        if rtt_inflation > self.thresholds.max_rtt_inflation_pct:
            mask[self.ACTIONS.index("mirror")] = False
            if rtt_inflation > self.thresholds.max_rtt_inflation_pct * 2:
                mask[self.ACTIONS.index("block")] = False

        # Catastrophic backlog: only allow lightweight actions
        if backlog_peak_pct > self.thresholds.max_backlog_peak_pct:
            mask[self.ACTIONS.index("mirror")] = False
            mask[self.ACTIONS.index("block")] = False
            mask[self.ACTIONS.index("quarantine")] = False

        # Safety: at least "allow" should always be available
        if not mask.any():
            mask[self.ACTIONS.index("allow")] = True

        return mask

    def check_constraint_satisfaction(
        self,
        controller_queue_pct: float,
        flow_table_pct: float,
        rtt_inflation: float,
    ) -> Dict[str, bool]:
        """Check which safety constraints are satisfied."""
        return {
            "controller_queue_ok": controller_queue_pct <= self.thresholds.max_controller_queue_pct,
            "flow_table_ok": flow_table_pct <= self.thresholds.max_flow_table_pct,
            "rtt_ok": rtt_inflation <= self.thresholds.max_rtt_inflation_pct,
            "all_satisfied": (
                controller_queue_pct <= self.thresholds.max_controller_queue_pct
                and flow_table_pct <= self.thresholds.max_flow_table_pct
                and rtt_inflation <= self.thresholds.max_rtt_inflation_pct
            ),
        }

    def update_thresholds(self, new_thresholds: SafetyThresholds):
        """Update thresholds from governance engine."""
        self.thresholds = new_thresholds
