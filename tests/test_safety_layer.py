"""Tests for the safety layer."""

import pytest
import numpy as np
from sdn_iot_defense.fast_timescale.safety_layer import SafetyLayer, SafetyThresholds


class TestSafetyLayer:
    def setup_method(self):
        self.layer = SafetyLayer()

    def test_default_mask_all_allowed(self):
        mask = self.layer.get_mask(
            controller_queue_pct=0.1,
            flow_table_pct=0.1,
            rtt_inflation=0.01,
            backlog_peak_pct=0.1,
        )
        assert mask.all()  # All actions allowed under light load

    def test_overload_masking(self):
        mask = self.layer.get_mask(
            controller_queue_pct=0.95,
            flow_table_pct=0.5,
            rtt_inflation=0.01,
            backlog_peak_pct=0.5,
        )
        # Under high controller load, aggressive actions should be masked
        assert not mask[4]  # mirror should be masked

    def test_catastrophic_masking(self):
        mask = self.layer.get_mask(
            controller_queue_pct=0.5,
            flow_table_pct=0.5,
            rtt_inflation=0.01,
            backlog_peak_pct=0.99,
        )
        # Only lightweight actions allowed
        assert mask[0]  # allow always allowed
        assert not mask[4]  # mirror masked

    def test_always_has_action(self):
        """Safety: at least one action should always be available."""
        mask = self.layer.get_mask(
            controller_queue_pct=0.99,
            flow_table_pct=0.99,
            rtt_inflation=0.99,
            backlog_peak_pct=0.99,
        )
        assert mask.any()

    def test_constraint_satisfaction(self):
        result = self.layer.check_constraint_satisfaction(
            controller_queue_pct=0.5,
            flow_table_pct=0.5,
            rtt_inflation=0.05,
        )
        assert result["all_satisfied"]

    def test_constraint_violation(self):
        result = self.layer.check_constraint_satisfaction(
            controller_queue_pct=0.95,
            flow_table_pct=0.5,
            rtt_inflation=0.05,
        )
        assert not result["controller_queue_ok"]
        assert not result["all_satisfied"]

    def test_custom_thresholds(self):
        thresholds = SafetyThresholds(max_controller_queue_pct=0.5)
        layer = SafetyLayer(thresholds)
        mask = layer.get_mask(
            controller_queue_pct=0.6,
            flow_table_pct=0.1,
            rtt_inflation=0.01,
            backlog_peak_pct=0.1,
        )
        # Should mask some actions at 60% since threshold is 50%
        assert not mask.all()
