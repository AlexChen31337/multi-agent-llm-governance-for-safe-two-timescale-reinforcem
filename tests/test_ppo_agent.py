"""Tests for the PPO agent with action masking."""

import pytest
import numpy as np
from sdn_iot_defense.config import Config
from sdn_iot_defense.fast_timescale.ppo_agent import PPOAgent, ActorCritic


class TestPPOAgent:
    def setup_method(self):
        self.config = Config(
            num_switches=2, observation_dim=32, action_dim=5,
            ppo_hidden_dim=64, seed=42, device="cpu",
        )
        self.agent = PPOAgent(self.config, switch_id=0)

    def test_act(self):
        obs = np.random.randn(self.config.observation_dim).astype(np.float32)
        action = self.agent.act(obs)
        assert isinstance(action, int)
        assert 0 <= action < self.config.action_dim

    def test_act_with_mask(self):
        obs = np.random.randn(self.config.observation_dim).astype(np.float32)
        mask = np.array([True, True, False, False, False])
        action = self.agent.act(obs, action_mask=mask)
        assert action in [0, 1]  # Only masked actions

    def test_deterministic_act(self):
        obs = np.random.randn(self.config.observation_dim).astype(np.float32)
        a1 = self.agent.act(obs, deterministic=True)
        a2 = self.agent.act(obs, deterministic=True)
        assert a1 == a2

    def test_remember_and_update(self):
        obs = np.random.randn(self.config.observation_dim).astype(np.float32)
        
        for _ in range(70):  # Enough for a batch
            next_obs = np.random.randn(self.config.observation_dim).astype(np.float32)
            action = self.agent.act(obs)
            self.agent.remember(obs, action, 1.0, next_obs, False)
            obs = next_obs
        
        metrics = self.agent.update()
        assert "policy_loss" in metrics
        assert "value_loss" in metrics

    def test_save_load(self, tmp_path):
        obs = np.random.randn(self.config.observation_dim).astype(np.float32)
        a1 = self.agent.act(obs, deterministic=True)
        
        path = str(tmp_path / "agent.pt")
        self.agent.save(path)
        
        new_agent = PPOAgent(self.config, switch_id=0)
        new_agent.load(path)
        a2 = new_agent.act(obs, deterministic=True)
        assert a1 == a2


class TestActorCritic:
    def test_forward(self):
        net = ActorCritic(obs_dim=32, action_dim=5, hidden_dim=64)
        x = torch.randn(1, 32)
        logits, value = net(x)
        assert logits.shape == (1, 5)
        assert value.shape == (1, 1)

    def test_masked_forward(self):
        net = ActorCritic(obs_dim=32, action_dim=5, hidden_dim=64)
        x = torch.randn(1, 32)
        mask = torch.BoolTensor([[True, True, False, False, False]])
        logits, value = net(x, mask)
        
        # Masked logits should be -inf
        assert logits[0, 2] == float('-inf')
        assert logits[0, 3] == float('-inf')
        assert logits[0, 4] == float('-inf')


import torch
