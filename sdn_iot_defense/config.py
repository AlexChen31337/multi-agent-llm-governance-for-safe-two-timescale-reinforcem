"""Configuration and hyperparameters for the SDN-IoT defense framework."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Main configuration for the two-timescale SDN-IoT defense system."""

    # Environment
    num_switches: int = 8
    num_hosts_per_switch: int = 10
    max_flows_per_switch: int = 1000
    controller_queue_capacity: int = 500
    link_bandwidth_mbps: float = 100.0
    topology: str = "fat_tree"  # fat_tree, spine_leaf, mesh

    # Traffic generation
    normal_traffic_rate: float = 0.7  # probability of benign flow
    attack_types: list = field(default_factory=lambda: [
        "ddos_syn_flood",
        "ddos_udp_flood",
        "port_scan",
        "dns_amplification",
        "slowloris",
    ])
    attack_intensity: float = 0.3  # fraction of traffic that is adversarial
    traffic_heterogeneity: float = 0.5  # variation across switches

    # Fast timescale PPO
    ppo_lr: float = 3e-4
    ppo_gamma: float = 0.99
    ppo_lambda_gae: float = 0.95
    ppo_clip_epsilon: float = 0.2
    ppo_epochs: int = 10
    ppo_batch_size: int = 64
    ppo_hidden_dim: int = 128
    ppo_num_layers: int = 2
    rollout_length: int = 256
    observation_dim: int = 32  # flow features + controller state
    action_dim: int = 5  # mitigation actions

    # Safety constraints
    max_controller_queue_pct: float = 0.8  # max queue utilization before safety mask
    max_flow_table_pct: float = 0.9
    max_rtt_inflation_pct: float = 0.15
    safety_mask_aggressive: bool = True

    # Slow timescale governance
    governance_interval: int = 50  # episodes between governance cycles
    max_governance_cycles: int = 20
    stress_test_episodes: int = 10
    non_regression_threshold: float = 0.02  # max allowed metric degradation
    safety_validation_strict: bool = True

    # LLM governance agents
    llm_model: str = "gpt-4"
    llm_temperature: float = 0.3
    evaluator_system_prompt: str = ""
    proposer_system_prompt: str = ""
    validator_system_prompt: str = ""

    # Training
    num_episodes: int = 1000
    max_steps_per_episode: int = 500
    seed: Optional[int] = 42
    device: str = "auto"  # auto, cpu, cuda
    log_interval: int = 10
    save_interval: int = 100

    # Metrics
    metrics_window: int = 100  # rolling window for metric computation

    def __post_init__(self):
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.evaluator_system_prompt = (
            "You are an expert SDN security analyst. Analyze the current defense "
            "metrics and constitution to identify weaknesses and improvement areas. "
            "Output structured analysis in JSON format."
        )
        self.proposer_system_prompt = (
            "You are an expert SDN policy architect. Based on the evaluator's analysis, "
            "propose specific modifications to the policy constitution. Output changes "
            "as structured JSON deltas (ΔΠ)."
        )
        self.validator_system_prompt = (
            "You are a safety auditor for SDN defense policies. Validate proposed "
            "constitution changes against safety constraints. Check for regressions "
            "and potential instabilities. Output validation results in JSON."
        )
