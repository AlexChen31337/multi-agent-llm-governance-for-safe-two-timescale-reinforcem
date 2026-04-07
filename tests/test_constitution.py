"""Tests for the constitution module."""

import pytest
from sdn_iot_defense.slow_timescale.constitution import (
    PolicyConstitution, ConstitutionDelta, ActionPolicy,
    SafetyThresholds, RewardPriorities,
)


class TestConstitutionDelta:
    def test_empty_delta(self):
        delta = ConstitutionDelta(delta_id="test", rationale="test")
        assert delta.is_empty

    def test_non_empty_delta(self):
        delta = ConstitutionDelta(
            delta_id="test",
            rationale="test",
            safety_threshold_changes={"max_controller_queue_pct": 0.9},
        )
        assert not delta.is_empty


class TestActionPolicy:
    def test_default(self):
        p = ActionPolicy(traffic_class="test")
        assert len(p.admissible_actions) == 5
        assert p.default_action == "allow"

    def test_custom(self):
        p = ActionPolicy(
            traffic_class="ddos",
            admissible_actions=["block", "rate_limit"],
            default_action="block",
            confidence_threshold=0.3,
        )
        assert len(p.admissible_actions) == 2
        assert p.confidence_threshold == 0.3


class TestSafetyThresholds:
    def test_defaults(self):
        t = SafetyThresholds()
        assert t.max_controller_queue_pct == 0.8
        assert t.max_flow_table_pct == 0.9
        assert t.max_rtt_inflation_pct == 0.15
        assert t.aggressive_masking is True

    def test_validation(self):
        with pytest.raises(Exception):
            SafetyThresholds(max_controller_queue_pct=1.5)


class TestRewardPriorities:
    def test_defaults(self):
        p = RewardPriorities()
        assert p.detection_weight == 1.0
        assert p.qos_weight == 0.5
        assert p.false_negative_penalty == 3.0

    def test_validation(self):
        with pytest.raises(Exception):
            RewardPriorities(detection_weight=-1.0)
