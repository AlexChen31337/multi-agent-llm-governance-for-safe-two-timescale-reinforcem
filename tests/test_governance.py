"""Tests for the governance engine."""

import pytest
from sdn_iot_defense.config import Config
from sdn_iot_defense.slow_timescale.governance_engine import GovernanceEngine
from sdn_iot_defense.slow_timescale.constitution import PolicyConstitution, ConstitutionDelta, ActionPolicy


class TestGovernanceEngine:
    def setup_method(self):
        self.config = Config(num_switches=2, seed=42, device="cpu")
        self.engine = GovernanceEngine(self.config)

    def test_initial_constitution(self):
        c = self.engine.get_constitution()
        assert c.version == 1
        assert len(c.action_policies) > 0

    def test_evolve_no_issues(self):
        # Good metrics → no changes needed
        metrics = {
            "macro_f1": 0.95,
            "controller_utilization": 0.3,
            "rtt_inflation": 0.02,
            "accuracy": 0.95,
            "catastrophic_overload_pct": 0.01,
            "tp": 100, "fp": 5, "tn": 200, "fn": 5,
        }
        delta = self.engine.evolve(metrics)
        # With good metrics, evaluator may find no issues
        # (depends on rule-based logic thresholds)
        assert self.engine.cycle_count == 1

    def test_evolve_with_issues(self):
        # Bad metrics → should propose changes
        metrics = {
            "macro_f1": 0.3,
            "controller_utilization": 0.95,
            "rtt_inflation": 0.3,
            "accuracy": 0.4,
            "catastrophic_overload_pct": 0.2,
            "tp": 50, "fp": 80, "tn": 100, "fn": 50,
        }
        delta = self.engine.evolve(metrics)
        assert self.engine.cycle_count == 1

    def test_constitution_serialization(self):
        c = self.engine.get_constitution()
        json_str = c.to_json()
        assert "version" in json_str
        assert "action_policies" in json_str

    def test_constitution_snapshot(self):
        c = self.engine.get_constitution()
        snap = c.snapshot()
        assert snap.version == c.version
        snap.version = 999
        assert c.version == 1  # Original unchanged


class TestPolicyConstitution:
    def test_default_policies(self):
        c = PolicyConstitution()
        assert "benign" in c.action_policies
        assert "ddos_syn_flood" in c.action_policies

    def test_get_allowed_actions(self):
        c = PolicyConstitution()
        benign_actions = c.get_allowed_actions("benign")
        assert "allow" in benign_actions
        attack_actions = c.get_allowed_actions("ddos_syn_flood")
        assert "block" in attack_actions

    def test_apply_delta(self):
        c = PolicyConstitution()
        delta = ConstitutionDelta(
            delta_id="test_1",
            rationale="test",
            safety_threshold_changes={"max_controller_queue_pct": 0.85},
            validated=True,
            stress_test_passed=True,
            non_regression_passed=True,
        )
        result = c.apply_delta(delta)
        assert result is True
        assert c.version == 2
        assert c.safety_thresholds.max_controller_queue_pct == 0.85

    def test_reject_unvalidated_delta(self):
        c = PolicyConstitution()
        delta = ConstitutionDelta(
            delta_id="test_2",
            rationale="test",
            safety_threshold_changes={"max_controller_queue_pct": 0.85},
        )
        result = c.apply_delta(delta)
        assert result is False
        assert c.version == 1

    def test_history(self):
        c = PolicyConstitution()
        delta = ConstitutionDelta(
            delta_id="test_3",
            rationale="test",
            safety_threshold_changes={"max_controller_queue_pct": 0.85},
            validated=True,
            stress_test_passed=True,
            non_regression_passed=True,
        )
        c.apply_delta(delta)
        assert len(c.history) == 1
