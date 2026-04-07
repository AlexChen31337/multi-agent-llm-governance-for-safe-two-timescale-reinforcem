"""Governance engine — orchestrates the multi-agent LLM governance cycle."""

from typing import Dict, Any, Optional, List
from ..config import Config
from .constitution import PolicyConstitution, ConstitutionDelta
from .evaluator import EvaluatorAgent
from .proposer import ProposerAgent
from .validator import ValidatorAgent
from ..fast_timescale.ppo_agent import PPOAgent
from ..fast_timescale.safety_layer import SafetyThresholds
from ..fast_timescale.reward import RewardPriorities


class GovernanceEngine:
    """
    The multi-agent LLM governance engine.
    
    Orchestrates the three governance agents (Evaluator → Proposer → Validator)
    to evolve the policy constitution Π through validated ΔΠ updates.
    
    This is the slow timescale component of the two-timescale architecture:
    - Evaluates defense metrics
    - Proposes constitution changes
    - Validates through stress testing and non-regression checks
    - Deploys only if all gates pass
    
    Ensures auditable policy evolution without retraining RL agents.
    """

    def __init__(self, config: Optional[Config] = None, llm_client=None):
        self.config = config or Config()
        self.llm_client = llm_client

        # Constitution
        self.constitution = PolicyConstitution()

        # Governance agents
        self.evaluator = EvaluatorAgent(self.config, llm_client)
        self.proposer = ProposerAgent(self.config, llm_client)
        self.validator = ValidatorAgent(self.config, llm_client)

        # Tracking
        self.cycle_count = 0
        self.evolution_history: List[Dict[str, Any]] = []

    def evolve(
        self,
        metrics: Dict[str, float],
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> Optional[ConstitutionDelta]:
        """
        Run one governance cycle: Evaluate → Propose → Validate.
        
        Args:
            metrics: Current episode metrics
            baseline_metrics: Baseline for non-regression check
            
        Returns:
            Validated ConstitutionDelta if changes warranted and passed, None otherwise
        """
        self.cycle_count += 1
        cycle_record = {
            "cycle": self.cycle_count,
            "metrics_snapshot": metrics.copy(),
            "evaluation": None,
            "proposal": None,
            "validation": None,
            "applied": False,
        }

        # Step 1: Evaluate
        evaluation = self.evaluator.evaluate(metrics, self.constitution)
        cycle_record["evaluation"] = evaluation

        # Step 2: Propose
        delta = self.proposer.propose(evaluation, self.constitution)
        cycle_record["proposal"] = {
            "delta_id": delta.delta_id if delta else None,
            "rationale": delta.rationale if delta else None,
        }

        if delta is None or delta.is_empty:
            self.evolution_history.append(cycle_record)
            return None

        # Step 3: Validate
        baseline = baseline_metrics or metrics
        passed, validated_delta, validation_report = self.validator.validate(
            delta, self.constitution, baseline
        )
        cycle_record["validation"] = validation_report

        if passed:
            cycle_record["applied"] = True
            self.evolution_history.append(cycle_record)
            return validated_delta

        self.evolution_history.append(cycle_record)
        return None

    def apply(self, delta: ConstitutionDelta, agents: Dict[str, PPOAgent]) -> bool:
        """
        Apply a validated ΔΠ to the constitution and propagate to all agents.
        
        Args:
            delta: Validated constitution delta
            agents: Dict of switch_id -> PPOAgent
            
        Returns:
            True if applied successfully
        """
        if not delta.validated or not delta.stress_test_passed or not delta.non_regression_passed:
            return False

        # Apply to constitution
        success = self.constitution.apply_delta(delta)
        if not success:
            return False

        # Propagate to all agents
        new_safety = SafetyThresholds(
            max_controller_queue_pct=self.constitution.safety_thresholds.max_controller_queue_pct,
            max_flow_table_pct=self.constitution.safety_thresholds.max_flow_table_pct,
            max_rtt_inflation_pct=self.constitution.safety_thresholds.max_rtt_inflation_pct,
            max_backlog_peak_pct=self.constitution.safety_thresholds.max_backlog_peak_pct,
            aggressive_masking=self.constitution.safety_thresholds.aggressive_masking,
        )

        for agent in agents.values():
            agent.update_safety_thresholds(new_safety)

        return True

    def get_constitution(self) -> PolicyConstitution:
        """Get current constitution."""
        return self.constitution

    def get_history(self) -> List[Dict[str, Any]]:
        """Get governance evolution history."""
        return self.evolution_history

    def get_allowed_actions(self, traffic_class: str):
        """Get allowed actions from current constitution."""
        return self.constitution.get_allowed_actions(traffic_class)
