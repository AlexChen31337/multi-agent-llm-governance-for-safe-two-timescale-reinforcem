"""Per-switch PPO agent with action masking for controller-aware mitigation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from ..config import Config
from .safety_layer import SafetyLayer, SafetyThresholds


@dataclass
class Transition:
    """A single transition in the rollout buffer."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: float
    value: float
    mask: np.ndarray


class ActorCritic(nn.Module):
    """
    Actor-Critic network with action masking support.
    
    The actor outputs logits which are masked by the safety layer
    before sampling, ensuring only valid actions are taken.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()

        layers = [nn.Linear(obs_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])

        self.shared = nn.Sequential(*layers)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Small init for action head
        nn.init.orthogonal_(self.actor.weight, gain=0.01)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning action logits and state value.
        
        Args:
            x: Observation tensor
            mask: Boolean mask (True=allowed). If None, all actions allowed.
            
        Returns:
            (masked_logits, value)
        """
        features = self.shared(x)
        logits = self.actor(features)
        value = self.critic(features)

        if mask is not None:
            # Mask disallowed actions with large negative value
            logits = logits.masked_fill(~mask, float('-inf'))

        return logits, value


class PPOAgent:
    """
    Proximal Policy Optimization agent with safety-constrained action masking.
    
    Implements the fast-timescale per-switch agent from the paper (Section III-A).
    Key features:
    - Action masking from safety layer based on controller state
    - Clipped surrogate objective for stable policy updates
    - GAE for advantage estimation
    - Entropy bonus for exploration
    """

    def __init__(self, config: Optional[Config] = None, switch_id: int = 0):
        self.config = config or Config()
        self.switch_id = switch_id

        self.device = torch.device(self.config.device)

        # Networks
        self.network = ActorCritic(
            obs_dim=self.config.observation_dim,
            action_dim=self.config.action_dim,
            hidden_dim=self.config.ppo_hidden_dim,
            num_layers=self.config.ppo_num_layers,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.config.ppo_lr
        )

        # Safety layer
        self.safety = SafetyLayer()

        # Rollout buffer
        self.buffer: List[Transition] = []

        # Tracking
        self._step_count = 0

    def act(
        self,
        observation: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> int:
        """
        Select action given observation and optional safety mask.
        
        Args:
            observation: Environment observation
            action_mask: Boolean mask (True=allowed) from safety layer
            deterministic: If True, pick greedy action
            
        Returns:
            Action index
        """
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        mask_tensor = None
        if action_mask is not None:
            mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.network(obs_tensor, mask_tensor)

        if deterministic:
            action = logits.argmax(dim=-1).item()
            log_prob = 0.0
        else:
            # Handle all-masked case
            probs = F.softmax(logits, dim=-1)
            # If any NaN from all-masked, use uniform over allowed
            if torch.isnan(probs).any():
                if mask_tensor is not None:
                    probs = mask_tensor.float()
                else:
                    probs = torch.ones_like(probs)
                probs = probs / probs.sum()

            dist = Categorical(probs)
            action = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action).to(self.device)).item()

        return int(action)

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        action_mask: Optional[np.ndarray] = None,
    ):
        """Store transition in rollout buffer."""
        if action_mask is None:
            action_mask = np.ones(self.config.action_dim, dtype=bool)

        obs_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _, value = self.network(obs_tensor, mask_tensor)

        log_prob = 0.0  # Approximate; in production, store from act()

        self.buffer.append(Transition(
            state=state, action=action, reward=reward,
            next_state=next_state, done=done,
            log_prob=log_prob, value=value.item(),
            mask=action_mask,
        ))

    def update(self) -> Dict[str, float]:
        """
        Update policy using PPO with clipped surrogate objective.
        
        Returns:
            Dict of training metrics
        """
        if len(self.buffer) < self.config.ppo_batch_size:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Compute returns and advantages (GAE)
        transitions = self.buffer[:]
        self.buffer.clear()

        rewards = np.array([t.reward for t in transitions])
        values = np.array([t.value for t in transitions])
        dones = np.array([t.done for t in transitions])

        # GAE computation
        advantages = np.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            delta = rewards[t] + self.config.ppo_gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.config.ppo_gamma * self.config.ppo_lambda_gae * (1 - dones[t]) * last_gae

        returns = advantages + values

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        states = torch.FloatTensor(np.stack([t.state for t in transitions])).to(self.device)
        actions = torch.LongTensor([t.action for t in transitions]).to(self.device)
        masks = torch.BoolTensor(np.stack([t.mask for t in transitions])).to(self.device)
        old_log_probs = torch.FloatTensor([t.log_prob for t in transitions]).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # PPO update epochs
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0

        for _ in range(self.config.ppo_epochs):
            # Mini-batch updates
            indices = np.arange(len(transitions))
            np.random.shuffle(indices)

            for start in range(0, len(transitions), self.config.ppo_batch_size):
                idx = indices[start:start + self.config.ppo_batch_size]
                if len(idx) < 4:
                    continue

                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_masks = masks[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_advantages = advantages_t[idx]
                batch_returns = returns_t[idx]

                # Forward pass
                logits, values_pred = self.network(batch_states, batch_masks)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # Clipped surrogate loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 1 - self.config.ppo_clip_epsilon,
                    1 + self.config.ppo_clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values_pred.squeeze(), batch_returns)

                # Total loss
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1

        self._step_count += 1

        if num_updates == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        return {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
        }

    def get_safety_thresholds(self) -> SafetyThresholds:
        """Get current safety thresholds."""
        return self.safety.thresholds

    def update_safety_thresholds(self, thresholds: SafetyThresholds):
        """Update safety thresholds from governance engine."""
        self.safety.update_thresholds(thresholds)

    def save(self, path: str):
        """Save agent state."""
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
        }, path)

    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self._step_count = checkpoint["step_count"]
