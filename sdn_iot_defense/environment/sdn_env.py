"""SDN-IoT simulation environment combining traffic, controller, and agents."""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

from ..config import Config
from .traffic_generator import TrafficGenerator, Flow, TrafficClass
from .controller_model import ControllerModel


# Action space: mitigation actions per flow
ACTIONS = ["allow", "rate_limit", "quarantine", "block", "mirror"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}


@dataclass
class StepResult:
    """Result of a single environment step."""
    observations: Dict[str, np.ndarray]
    rewards: Dict[str, float]
    dones: Dict[str, bool]
    info: Dict[str, Any]


class SDNIoTEnv:
    """
    Gymnasium-style SDN-IoT defense environment.
    
    Models the closed-loop interaction between:
    - Per-switch RL agents that choose mitigation actions
    - The SDN controller with queue dynamics and processing constraints
    - Heterogeneous IoT traffic (benign + adversarial)
    
    Key design choices from the paper:
    1. Controller-aware mitigation: actions impact controller workload
    2. Safety constraints: action masking based on controller state
    3. Multi-objective: detection accuracy + QoS preservation
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.rng = np.random.RandomState(self.config.seed)

        # Components
        self.traffic_gen = TrafficGenerator(
            num_switches=self.config.num_switches,
            hosts_per_switch=self.config.num_hosts_per_switch,
            normal_rate=1.0 - self.config.attack_intensity,
            attack_types=self.config.attack_types,
            attack_intensity=self.config.attack_intensity,
            heterogeneity=self.config.traffic_heterogeneity,
            seed=self.config.seed,
        )
        self.controller = ControllerModel(
            capacity=self.config.controller_queue_capacity,
        )

        # Tracking
        self._timestep = 0
        self._episode = 0
        self._metrics_history: List[Dict] = []
        self._current_traffic: Dict[int, List[Flow]] = {}

        # Ground truth for evaluation
        self._tp = 0
        self._fp = 0
        self._tn = 0
        self._fn = 0

    @property
    def num_switches(self) -> int:
        return self.config.num_switches

    @property
    def action_dim(self) -> int:
        return len(ACTIONS)

    @property
    def observation_dim(self) -> int:
        return self.config.observation_dim

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset environment for new episode."""
        self._timestep = 0
        self._tp = self._fp = self._tn = self._fn = 0
        self.controller.reset()
        self.traffic_gen.reset()
        self._current_traffic = self.traffic_gen.generate_step(0)

        return self._get_observations()

    def step(self, actions: Dict[str, Any]) -> StepResult:
        """
        Execute one step in the environment.
        
        Args:
            actions: Dict mapping switch_id -> action (int index or string)
            
        Returns:
            StepResult with observations, rewards, dones, info
        """
        # Normalize actions to strings
        action_strs = {}
        for sid, act in actions.items():
            if isinstance(act, (int, np.integer)):
                action_strs[sid] = ACTIONS[int(act)]
            else:
                action_strs[sid] = str(act)

        # Count flows per switch for controller model
        flow_counts = {
            sid: len(flows) for sid, flows in self._current_traffic.items()
        }

        # Update controller state
        self.controller.step(action_strs, flow_counts)

        # Calculate rewards per switch
        rewards = {}
        for sid in range(self.num_switches):
            switch_key = f"switch_{sid}"
            action = action_strs.get(switch_key, "allow")
            flows = self._current_traffic.get(sid, [])
            rewards[switch_key] = self._compute_reward(
                action, flows, self.controller.state
            )
            self._update_confusion(action, flows)

        # Advance timestep
        self._timestep += 1

        # Generate next traffic
        self._current_traffic = self.traffic_gen.generate_step(self._timestep)

        # Check done
        done = self._timestep >= self.config.max_steps_per_episode
        dones = {f"switch_{i}": done for i in range(self.num_switches)}

        # Info
        info = {
            "timestep": self._timestep,
            "controller_queue": self.controller.state.queue_depth,
            "controller_utilization": self.controller.state.queue_utilization,
            "rtt_inflation": self.controller.get_rtt_inflation(),
        }

        observations = self._get_observations()
        return StepResult(
            observations=observations,
            rewards=rewards,
            dones=dones,
            info=info,
        )

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Build observation vectors for each switch agent."""
        controller_obs = self.controller.get_observation()
        observations = {}

        for sid in range(self.num_switches):
            flows = self._current_traffic.get(sid, [])
            switch_key = f"switch_{sid}"

            if flows:
                # Aggregate flow features
                flow_features = np.stack([f.to_features() for f in flows])
                agg_features = np.concatenate([
                    flow_features.mean(axis=0),
                    flow_features.std(axis=0),
                    flow_features.max(axis=0),
                ])
            else:
                agg_features = np.zeros(15, dtype=np.float32)

            # Pad or truncate to observation_dim
            obs = np.concatenate([agg_features, controller_obs])
            if len(obs) < self.config.observation_dim:
                obs = np.pad(obs, (0, self.config.observation_dim - len(obs)))
            else:
                obs = obs[:self.config.observation_dim]

            observations[switch_key] = obs.astype(np.float32)

        return observations

    def _compute_reward(
        self,
        action: str,
        flows: List[Flow],
        controller_state,
    ) -> float:
        """
        Compute reward with controller coupling (Section III-C of paper).
        
        Reward balances:
        1. Detection accuracy (correct mitigation of attacks)
        2. Controller health (avoiding overload)
        3. QoS preservation (minimal false positives)
        """
        reward = 0.0

        for flow in flows:
            if flow.is_malicious:
                # Reward for correctly mitigating attacks
                if action == "block":
                    reward += 2.0
                elif action == "quarantine":
                    reward += 1.5
                elif action == "rate_limit":
                    reward += 1.0
                elif action == "mirror":
                    reward += 0.5
                else:  # allow
                    reward -= 3.0  # Penalty for allowing attack
            else:
                # Penalty for incorrectly blocking benign traffic
                if action == "block":
                    reward -= 2.0
                elif action == "quarantine":
                    reward -= 1.0
                elif action == "rate_limit":
                    reward -= 0.3
                else:  # allow, mirror
                    reward += 0.5

        # Controller coupling penalty
        if controller_state.is_overloaded:
            reward -= 5.0  # Heavy penalty for controller overload

        # Queue pressure penalty (continuous)
        reward -= 0.5 * controller_state.queue_utilization

        # RTT inflation penalty
        rtt_inflation = self.controller.get_rtt_inflation()
        if rtt_inflation > self.config.max_rtt_inflation_pct:
            reward -= 2.0 * rtt_inflation

        # Normalize by flow count
        if flows:
            reward /= len(flows)

        return reward

    def _update_confusion(self, action: str, flows: List[Flow]):
        """Update confusion matrix counters."""
        for flow in flows:
            is_attack = flow.is_malicious
            is_blocked = action in ("block", "quarantine")

            if is_attack and is_blocked:
                self._tp += 1
            elif is_attack and not is_blocked:
                self._fn += 1
            elif not is_attack and is_blocked:
                self._fp += 1
            else:
                self._tn += 1

    def get_action_mask(self, switch_id: int) -> np.ndarray:
        """
        Get action mask based on current safety constraints.
        
        Returns boolean array where True = action is allowed.
        Based on Section III-B (safety layer) of the paper.
        """
        mask = np.ones(len(ACTIONS), dtype=bool)
        ctrl = self.controller.state

        # If controller is near capacity, mask aggressive actions
        if ctrl.queue_utilization > self.config.max_controller_queue_pct:
            # Block and quarantine require flow mods → mask when overloaded
            mask[ACTION_TO_IDX["mirror"]] = False  # Most expensive
            if ctrl.queue_utilization > 0.9:
                mask[ACTION_TO_IDX["block"]] = False
                mask[ACTION_TO_IDX["quarantine"]] = False

        # If flow table is nearly full, prefer lightweight actions
        # (modeled via controller state proxy)
        if ctrl.avg_processing_delay_ms > 5.0:
            mask[ACTION_TO_IDX["mirror"]] = False

        return mask

    def get_metrics(self) -> Dict[str, float]:
        """Compute current episode metrics."""
        total = self._tp + self._fp + self._tn + self._fn
        if total == 0:
            return {
                "macro_f1": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "accuracy": 0.0,
                "controller_utilization": self.controller.state.queue_utilization,
                "rtt_inflation": self.controller.get_rtt_inflation(),
                "backlog_peak": max(self.controller.state.backlog_history) if self.controller.state.backlog_history else 0,
            }

        precision = self._tp / max(self._tp + self._fp, 1)
        recall = self._tp / max(self._tp + self._fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        accuracy = (self._tp + self._tn) / total

        # Macro-F1 (average of per-class F1)
        # For binary: benign class F1
        benign_precision = self._tn / max(self._tn + self._fn, 1)
        benign_recall = self._tn / max(self._tn + self._fp, 1)
        benign_f1 = 2 * benign_precision * benign_recall / max(benign_precision + benign_recall, 1e-8)
        macro_f1 = (f1 + benign_f1) / 2.0

        return {
            "macro_f1": macro_f1,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
            "attack_f1": f1,
            "benign_f1": benign_f1,
            "tp": self._tp,
            "fp": self._fp,
            "tn": self._tn,
            "fn": self._fn,
            "controller_utilization": self.controller.state.queue_utilization,
            "rtt_inflation": self.controller.get_rtt_inflation(),
            "backlog_peak": max(self.controller.state.backlog_history) if self.controller.state.backlog_history else 0,
            "catastrophic_overload_pct": sum(
                1 for b in self.controller.state.backlog_history
                if b > self.config.controller_queue_capacity * 0.9
            ) / max(len(self.controller.state.backlog_history), 1),
        }
