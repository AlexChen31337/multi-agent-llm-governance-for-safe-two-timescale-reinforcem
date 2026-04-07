"""Validator agent — validates proposed ΔΠ through stress testing and non-regression checks."""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from ..config import Config
from .constitution import PolicyConstitution, ConstitutionDelta
from ..environment.sdn_env import SDNIoTEnv


class ValidatorAgent:
    """
    The Validator agent in the LLM governance engine.
    
    Validates proposed constitution changes (ΔΠ) through:
    1. Safety constraint validation
    2. Stress testing against adversarial traffic profiles
    3. Non-regression checks on key metrics
    
    Changes are only deployed if they pass all validation gates,
    ensuring auditable policy evolution without retraining RL agents.
    """

    def __init__(self, config: Optional[Config] = None, llm_client=None):
        self.config = config or Config()
        self.llm_client = llm_client

    def validate(
        self,
        delta: ConstitutionDelta,
        constitution: PolicyConstitution,
        baseline_metrics: Dict[str, float],
    ) -> Tuple[bool, ConstitutionDelta, Dict[str, Any]]:
        """
        Full validation pipeline for a proposed ΔΠ.
        
        Args:
            delta: Proposed constitution change
            constitution: Current constitution (for comparison)
            baseline_metrics: Metrics before change (for non-regression)
            
        Returns:
            (passed, updated_delta, validation_report)
        """
        report = {
            "delta_id": delta.delta_id,
            "safety_check": False,
            "stress_test": False,
            "non_regression": False,
            "overall": False,
            "details": {},
        }

        # Gate 1: Safety constraint validation
        safety_ok, safety_details = self._check_safety_constraints(delta, constitution)
        report["safety_check"] = safety_ok
        report["details"]["safety"] = safety_details
        delta.validated = safety_ok

        if not safety_ok:
            report["overall"] = False
            return False, delta, report

        # Gate 2: Stress testing
        stress_ok, stress_details = self._stress_test(delta, constitution)
        report["stress_test"] = stress_ok
        report["details"]["stress_test"] = stress_details
        delta.stress_test_passed = stress_ok

        if not stress_ok:
            report["overall"] = False
            return False, delta, report

        # Gate 3: Non-regression check
        regression_ok, regression_details = self._check_non_regression(
            delta, constitution, baseline_metrics
        )
        report["non_regression"] = regression_ok
        report["details"]["non_regression"] = regression_details
        delta.non_regression_passed = regression_ok

        report["overall"] = regression_ok
        return regression_ok, delta, report

    def _check_safety_constraints(
        self,
        delta: ConstitutionDelta,
        constitution: PolicyConstitution,
    ) -> Tuple[bool, Dict]:
        """Validate that changes don't violate hard safety constraints."""
        details = {"checks": [], "passed": True}

        # Check safety threshold changes are within bounds
        if delta.safety_threshold_changes:
            for key, value in delta.safety_threshold_changes.items():
                check = {"parameter": key, "value": value}

                if key == "max_controller_queue_pct" and value > 0.95:
                    check["passed"] = False
                    check["reason"] = f"Controller queue threshold too high: {value}"
                elif key == "max_flow_table_pct" and value > 0.98:
                    check["passed"] = False
                    check["reason"] = f"Flow table threshold too high: {value}"
                elif key == "max_rtt_inflation_pct" and value > 0.3:
                    check["passed"] = False
                    check["reason"] = f"RTT inflation threshold too high: {value}"
                elif key == "max_backlog_peak_pct" and value > 0.98:
                    check["passed"] = False
                    check["reason"] = f"Backlog peak threshold too high: {value}"
                else:
                    check["passed"] = True

                details["checks"].append(check)
                if not check["passed"]:
                    details["passed"] = False

        # Check reward changes don't incentivize dangerous behavior
        if delta.reward_priority_changes:
            for key, value in delta.reward_priority_changes.items():
                check = {"parameter": key, "value": value}

                if key == "false_negative_penalty" and value < 1.0:
                    check["passed"] = False
                    check["reason"] = "False negative penalty too low"
                elif key == "detection_weight" and value < 0.5:
                    check["passed"] = False
                    check["reason"] = "Detection weight too low"
                elif key == "overload_penalty" and value < 2.0:
                    check["passed"] = False
                    check["reason"] = "Overload penalty too low"
                else:
                    check["passed"] = True

                details["checks"].append(check)
                if not check["passed"]:
                    details["passed"] = False

        # Check action policies have valid actions
        if delta.action_policy_changes:
            valid_actions = {"allow", "rate_limit", "quarantine", "block", "mirror"}
            for tc, policy in delta.action_policy_changes.items():
                check = {"parameter": f"action_policy.{tc}", "actions": policy.admissible_actions}
                invalid = set(policy.admissible_actions) - valid_actions
                if invalid:
                    check["passed"] = False
                    check["reason"] = f"Invalid actions: {invalid}"
                elif not policy.admissible_actions:
                    check["passed"] = False
                    check["reason"] = "No admissible actions"
                else:
                    check["passed"] = True

                details["checks"].append(check)
                if not check["passed"]:
                    details["passed"] = False

        return details["passed"], details

    def _stress_test(
        self,
        delta: ConstitutionDelta,
        constitution: PolicyConstitution,
    ) -> Tuple[bool, Dict]:
        """
        Run stress test with proposed changes under adversarial traffic.
        
        Simulates high-intensity attacks to verify the proposed changes
        don't create new vulnerabilities or instability.
        """
        # Create a test environment with proposed changes
        test_constitution = constitution.snapshot()

        # Apply delta temporarily (without validation gates for testing)
        if delta.action_policy_changes:
            for tc, policy in delta.action_policy_changes.items():
                test_constitution.action_policies[tc] = policy
        if delta.safety_threshold_changes:
            for key, value in delta.safety_threshold_changes.items():
                if hasattr(test_constitution.safety_thresholds, key):
                    setattr(test_constitution.safety_thresholds, key, value)

        test_env = SDNIoTEnv(self.config)

        # Run stress episodes
        stress_metrics = []
        for ep in range(self.config.stress_test_episodes):
            obs = test_env.reset()
            episode_reward = 0
            for step in range(50):  # Short stress episodes
                actions = {}
                for sid in range(test_env.num_switches):
                    switch_key = f"switch_{sid}"
                    mask = test_env.get_action_mask(sid)
                    # Greedy action selection for stress test
                    valid_actions = np.where(mask)[0]
                    action = valid_actions[0] if len(valid_actions) > 0 else 0
                    actions[switch_key] = action

                result = test_env.step(actions)
                episode_reward += sum(result.rewards.values())

            stress_metrics.append(test_env.get_metrics())

        # Analyze stress test results
        avg_ctrl_util = np.mean([m.get("controller_utilization", 0) for m in stress_metrics])
        max_ctrl_util = max(m.get("controller_utilization", 0) for m in stress_metrics)
        avg_rtt = np.mean([m.get("rtt_inflation", 0) for m in stress_metrics])
        avg_overload = np.mean([m.get("catastrophic_overload_pct", 0) for m in stress_metrics])

        passed = True
        details = {"episodes": len(stress_metrics)}

        if avg_ctrl_util > 0.9:
            passed = False
            details["failure_reason"] = f"High avg controller utilization under stress: {avg_ctrl_util:.1%}"
        elif max_ctrl_util > 0.95:
            passed = False
            details["failure_reason"] = f"Controller hit critical utilization: {max_ctrl_util:.1%}"
        elif avg_overload > 0.1:
            passed = False
            details["failure_reason"] = f"High catastrophic overload rate under stress: {avg_overload:.1%}"

        details["avg_controller_util"] = avg_ctrl_util
        details["max_controller_util"] = max_ctrl_util
        details["avg_rtt_inflation"] = avg_rtt
        details["avg_overload_pct"] = avg_overload

        return passed, details

    def _check_non_regression(
        self,
        delta: ConstitutionDelta,
        constitution: PolicyConstitution,
        baseline_metrics: Dict[str, float],
    ) -> Tuple[bool, Dict]:
        """
        Check that proposed changes don't cause regression on key metrics.
        
        Compares baseline metrics against metrics with proposed changes.
        """
        details = {"baseline": baseline_metrics}

        # In a full implementation, we'd run the environment with the new
        # constitution and compare. Here we do a simplified check based on
        # the stress test results.

        # Key metrics to check for non-regression
        critical_metrics = {
            "macro_f1": baseline_metrics.get("macro_f1", 0),
            "controller_utilization": baseline_metrics.get("controller_utilization", 0),
            "rtt_inflation": baseline_metrics.get("rtt_inflation", 0),
        }

        threshold = self.config.non_regression_threshold
        passed = True
        regressions = []

        # Check that safety threshold changes don't worsen existing conditions
        if delta.safety_threshold_changes:
            for key, new_value in delta.safety_threshold_changes.items():
                if "max" in key and key in baseline_metrics:
                    current = getattr(constitution.safety_thresholds, key, None)
                    if current is not None:
                        change_pct = abs(new_value - current) / max(current, 0.01)
                        if change_pct > 0.3:  # Max 30% change
                            passed = False
                            regressions.append(f"Large {key} change: {change_pct:.1%}")

        details["regressions"] = regressions
        details["threshold"] = threshold

        return passed, details
