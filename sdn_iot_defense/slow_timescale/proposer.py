"""Proposer agent — proposes ΔΠ changes based on evaluator analysis."""

import json
import uuid
from typing import Dict, Any, Optional
from ..config import Config
from .constitution import PolicyConstitution, ConstitutionDelta, ActionPolicy


class ProposerAgent:
    """
    The Proposer agent in the LLM governance engine.
    
    Takes the evaluator's analysis and proposes specific, machine-parsable
    modifications to the policy constitution (ΔΠ).
    
    In production, uses an LLM. In simulation mode, uses rule-based proposals.
    """

    def __init__(self, config: Optional[Config] = None, llm_client=None):
        self.config = config or Config()
        self.llm_client = llm_client

    def propose(
        self,
        evaluation: Dict[str, Any],
        constitution: PolicyConstitution,
    ) -> Optional[ConstitutionDelta]:
        """
        Propose constitution changes based on evaluation.
        
        Args:
            evaluation: Output from EvaluatorAgent.evaluate()
            constitution: Current policy constitution
            
        Returns:
            ConstitutionDelta if changes are warranted, None otherwise
        """
        issues = evaluation.get("issues", [])

        if not issues:
            return None  # No changes needed

        if self.llm_client:
            return self._llm_propose(evaluation, constitution)
        else:
            return self._rule_based_propose(evaluation, constitution)

    def _rule_based_propose(
        self,
        evaluation: Dict[str, Any],
        constitution: PolicyConstitution,
    ) -> Optional[ConstitutionDelta]:
        """Rule-based proposal generation."""
        issues = evaluation.get("issues", [])
        safety_changes = {}
        reward_changes = {}
        policy_changes = {}

        for issue in issues:
            area = issue.get("area", "")
            severity = issue.get("severity", "low")

            if area == "detection":
                # Lower confidence thresholds for attack classes
                for tc, policy in constitution.action_policies.items():
                    if tc != "benign" and policy.confidence_threshold > 0.2:
                        policy_changes[tc] = ActionPolicy(
                            traffic_class=tc,
                            admissible_actions=policy.admissible_actions,
                            default_action=policy.default_action,
                            confidence_threshold=policy.confidence_threshold * 0.85,
                        )
                # Increase detection weight
                reward_changes["detection_weight"] = min(
                    2.0, constitution.reward_priorities.detection_weight * 1.1
                )
                reward_changes["false_negative_penalty"] = min(
                    5.0, constitution.reward_priorities.false_negative_penalty * 1.1
                )

            elif area == "controller_overload":
                # Relax controller threshold slightly
                safety_changes["max_controller_queue_pct"] = min(
                    0.95,
                    constitution.safety_thresholds.max_controller_queue_pct + 0.05,
                )
                reward_changes["controller_health_weight"] = min(
                    1.5, constitution.reward_priorities.controller_health_weight * 1.1
                )
                reward_changes["overload_penalty"] = min(
                    10.0, constitution.reward_priorities.overload_penalty * 1.1
                )

            elif area == "qos_degradation":
                safety_changes["max_rtt_inflation_pct"] = min(
                    0.3,
                    constitution.safety_thresholds.max_rtt_inflation_pct * 1.1,
                )
                reward_changes["qos_weight"] = min(
                    1.0, constitution.reward_priorities.qos_weight * 1.15
                )

            elif area == "false_positives":
                reward_changes["false_positive_penalty"] = min(
                    5.0, constitution.reward_priorities.false_positive_penalty * 1.2
                )
                # Add rate_limit as safer alternative
                for tc, policy in constitution.action_policies.items():
                    if tc != "benign" and "rate_limit" not in policy.admissible_actions:
                        new_policy = ActionPolicy(
                            traffic_class=tc,
                            admissible_actions=["rate_limit"] + policy.admissible_actions,
                            default_action=policy.default_action,
                            confidence_threshold=policy.confidence_threshold,
                        )
                        policy_changes[tc] = new_policy

            elif area == "catastrophic_overload":
                # Stricter safety thresholds
                safety_changes["max_backlog_peak_pct"] = max(
                    0.8,
                    constitution.safety_thresholds.max_backlog_peak_pct - 0.05,
                )
                safety_changes["aggressive_masking"] = True
                reward_changes["overload_penalty"] = min(
                    15.0, constitution.reward_priorities.overload_penalty * 1.3
                )

        if not safety_changes and not reward_changes and not policy_changes:
            return None

        return ConstitutionDelta(
            delta_id=f"delta_{uuid.uuid4().hex[:8]}",
            rationale=f"Addressing {len(issues)} identified issues: {', '.join(i['area'] for i in issues)}",
            action_policy_changes=policy_changes if policy_changes else None,
            safety_threshold_changes=safety_changes if safety_changes else None,
            reward_priority_changes=reward_changes if reward_changes else None,
            proposed_by="proposer_rule_based",
        )

    def _llm_propose(
        self,
        evaluation: Dict[str, Any],
        constitution: PolicyConstitution,
    ) -> Optional[ConstitutionDelta]:
        """LLM-based proposal generation."""
        prompt = f"""Based on the following evaluation of SDN-IoT defense performance, propose specific changes to the policy constitution.

Evaluation:
{json.dumps(evaluation, indent=2)}

Current Constitution (version {constitution.version}):
{constitution.to_json()}

Propose changes as a JSON object with these optional fields:
- action_policy_changes: dict of traffic_class -> {{traffic_class, admissible_actions, default_action, confidence_threshold}}
- safety_threshold_changes: dict of threshold_name -> new_value
- reward_priority_changes: dict of priority_name -> new_value
- rationale: string explaining the changes

Output ONLY valid JSON."""

        response = self.llm_client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {"role": "system", "content": self.config.proposer_system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.llm_temperature,
        )

        try:
            data = json.loads(response.choices[0].message.content)
            return ConstitutionDelta(
                delta_id=f"delta_{uuid.uuid4().hex[:8]}",
                rationale=data.get("rationale", "LLM-proposed changes"),
                action_policy_changes={
                    k: ActionPolicy(**v) for k, v in data.get("action_policy_changes", {}).items()
                } or None,
                safety_threshold_changes=data.get("safety_threshold_changes"),
                reward_priority_changes=data.get("reward_priority_changes"),
                proposed_by="proposer_llm",
            )
        except (json.JSONDecodeError, Exception):
            return self._rule_based_propose(evaluation, constitution)
