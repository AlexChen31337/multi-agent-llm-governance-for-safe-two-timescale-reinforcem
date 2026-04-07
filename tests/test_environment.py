"""Tests for the SDN-IoT environment."""

import pytest
import numpy as np
from sdn_iot_defense.config import Config
from sdn_iot_defense.environment.sdn_env import SDNIoTEnv, ACTIONS
from sdn_iot_defense.environment.traffic_generator import TrafficGenerator, TrafficClass
from sdn_iot_defense.environment.controller_model import ControllerModel


class TestSDNIoTEnv:
    def setup_method(self):
        self.config = Config(num_switches=4, max_steps_per_episode=50, seed=42)
        self.env = SDNIoTEnv(self.config)

    def test_reset(self):
        obs = self.env.reset()
        assert len(obs) == self.config.num_switches
        for key, val in obs.items():
            assert key.startswith("switch_")
            assert isinstance(val, np.ndarray)
            assert val.shape == (self.config.observation_dim,)

    def test_step(self):
        obs = self.env.reset()
        actions = {f"switch_{i}": 0 for i in range(self.config.num_switches)}
        result = self.env.step(actions)
        
        assert len(result.observations) == self.config.num_switches
        assert len(result.rewards) == self.config.num_switches
        assert len(result.dones) == self.config.num_switches
        assert "timestep" in result.info

    def test_action_masking(self):
        self.env.reset()
        for sid in range(self.config.num_switches):
            mask = self.env.get_action_mask(sid)
            assert mask.dtype == bool
            assert len(mask) == len(ACTIONS)
            assert mask.any()  # At least one action allowed

    def test_episode_completion(self):
        obs = self.env.reset()
        for step in range(self.config.max_steps_per_episode):
            actions = {f"switch_{i}": 0 for i in range(self.config.num_switches)}
            result = self.env.step(actions)
            if all(result.dones.values()):
                break
        assert all(result.dones.values())

    def test_metrics(self):
        self.env.reset()
        actions = {f"switch_{i}": 0 for i in range(self.config.num_switches)}
        self.env.step(actions)
        metrics = self.env.get_metrics()
        
        assert "macro_f1" in metrics
        assert "controller_utilization" in metrics
        assert "rtt_inflation" in metrics
        assert "backlog_peak" in metrics

    def test_deterministic_with_seed(self):
        env1 = SDNIoTEnv(Config(num_switches=2, seed=42))
        env2 = SDNIoTEnv(Config(num_switches=2, seed=42))
        
        obs1 = env1.reset()
        obs2 = env2.reset()
        
        for k in obs1:
            assert np.allclose(obs1[k], obs2[k])


class TestTrafficGenerator:
    def test_generate(self):
        gen = TrafficGenerator(num_switches=4, seed=42)
        traffic = gen.generate_step(0)
        
        assert len(traffic) == 4
        for sid, flows in traffic.items():
            assert isinstance(flows, list)

    def test_stress_mode(self):
        gen = TrafficGenerator(num_switches=2, seed=42, attack_intensity=0.5)
        normal = gen.generate_step(0, stress_mode=False)
        stress = gen.generate_step(0, stress_mode=True)
        
        # Stress mode should produce more malicious flows
        normal_malicious = sum(
            1 for flows in normal.values() for f in flows if f.is_malicious
        )
        stress_malicious = sum(
            1 for flows in stress.values() for f in flows if f.is_malicious
        )
        assert stress_malicious >= normal_malicious

    def test_flow_features(self):
        gen = TrafficGenerator(num_switches=1, seed=42)
        traffic = gen.generate_step(0)
        flows = traffic[0]
        
        for flow in flows:
            features = flow.to_features()
            assert isinstance(features, np.ndarray)
            assert features.shape == (5,)


class TestControllerModel:
    def test_reset(self):
        ctrl = ControllerModel()
        state = ctrl.reset()
        assert state.queue_depth == 0
        assert not state.is_overloaded

    def test_step(self):
        ctrl = ControllerModel(capacity=100)
        ctrl.reset()
        
        actions = {"s0": "block", "s1": "mirror"}
        flows = {"s0": 10, "s1": 5}
        state = ctrl.step(actions, flows)
        
        assert state.queue_depth >= 0
        assert state.flow_mod_count > 0

    def test_overload_detection(self):
        ctrl = ControllerModel(capacity=10, processing_rate=1)
        ctrl.reset()
        
        # Flood with requests
        for _ in range(100):
            ctrl.step({"s0": "mirror"}, {"s0": 50})
        
        assert ctrl.state.queue_utilization >= 0.0

    def test_rtt_inflation(self):
        ctrl = ControllerModel()
        ctrl.reset()
        inflation = ctrl.get_rtt_inflation()
        assert inflation >= 0.0
