"""Evaluator agent — analyzes defense metrics and identifies weaknesses."""

import json
from typing import Dict, Any, Optional
from ..config import Config
from .constitution import PolicyConstitution


class EvaluatorAgent:
    """
    The Evaluator agent in the LLM governance engine.
    
    Analyzes current defense metrics against the policy constitution
    to identify weaknesses, inefficiencies, and improvement opportunities.
    
    In production, this uses an LLM. In simulation mode, it uses
    rule-based analysis.
    """

    def __init__(self, config: Optional[Config] = None, llm_client=None):
        self.config = config or Config()
        self.llm_client = llm_client  # OpenAI/Anthropic client

    def evaluate(
        self,
        metrics: Dict[str, float],
        constitution: PolicyConstitution,
    ) -> Dict[str, Any]:
        """
        Evaluate current defense posture and identify issues.
        
        Args:
            metrics: Current episode metrics from environment
            constitution: Current policy constitution
            
        Returns:
            Structured analysis with identified issues and recommendations
        """
        if self.llm_client:
            return self._llm_evaluate(metrics, constitution)
        else:
            return self._rule_based_evaluate(metrics, constitution)

    def _rule_based_evaluate(self, metrics: Dict[str, float], constitution: PolicyConstitution) -> Dict[str, Any]:
        """Rule-based evaluation fallback."""
        issues = []
        strengths = []
        recommendations = []

        # Check detection performance
        macro_f1 = metrics.get("macro_f1", 0)
        if macro_f1 < 0.7:
            issues.append({
                "area": "detection",
                "severity": "high",
                "description": f"Low Macro-F1 score: {macro_f1:.3f}",
                "metric": macro_f1,
            })
            recommendations.append("Consider lowering confidence thresholds or expanding admissible actions for attack classes")

        # Check controller health
        ctrl_util = metrics.get("controller_utilization", 0)
        if ctrl_util > 0.7:
            issues.append({
                "area": "controller_overload",
                "severity": "high" if ctrl_util > 0.9 else "medium",
                "description": f"High controller utilization: {ctrl_util:.1%}",
                "metric": ctrl_util,
            })
            recommendations.append("Increase max_controller_queue_pct or reduce action costs")

        # Check QoS impact
        rtt_inflation = metrics.get("rtt_inflation", 0)
        if rtt_inflation > 0.1:
            issues.append({
                "area": "qos_degradation",
                "severity": "medium",
                "description": f"RTT inflation above threshold: {rtt_inflation:.1%}",
                "metric": rtt_inflation,
            })

        # Check false positive rate
        tp = metrics.get("tp", 0)
        fp = metrics.get("fp", 0)
        total_pos = tp + fp
        if total_pos > 0:
            fpr = fp / total_pos
            if fpr > 0.2:
                issues.append({
                    "area": "false_positives",
                    "severity": "medium",
                    "description": f"High false positive rate: {fpr:.1%}",
                    "metric": fpr,
                })
                recommendations.append("Increase false_positive_penalty in reward priorities")

        # Check catastrophic overload
        overload_pct = metrics.get("catastrophic_overload_pct", 0)
        if overload_pct > 0.05:
            issues.append({
                "area": "catastrophic_overload",
                "severity": "critical",
                "description": f"Catastrophic overload rate: {overload_pct:.1%}",
                "metric": overload_pct,
            })

        # Strengths
        if macro_f1 > 0.8:
            strengths.append("Strong detection performance")
        if ctrl_util < 0.5:
            strengths.append("Healthy controller utilization")
        if rtt_inflation < 0.05:
            strengths.append("Minimal QoS impact")

        return {
            "issues": issues,
            "strengths": strengths,
            "recommendations": recommendations,
            "overall_score": self._compute_overall_score(metrics),
            "constitution_version": constitution.version,
        }

    def _compute_overall_score(self, metrics: Dict[str, float]) -> float:
        """Compute overall defense score."""
        score = 0.0
        score += 0.4 * metrics.get("macro_f1", 0)
        score += 0.2 * max(0, 1 - metrics.get("controller_utilization", 1))
        score += 0.2 * max(0, 1 - metrics.get("rtt_inflation", 1))
        score += 0.1 * max(0, 1 - metrics.get("catastrophic_overload_pct", 0))
        score += 0.1 * metrics.get("accuracy", 0)
        return min(1.0, score)

    def _llm_evaluate(self, metrics: Dict[str, float], constitution: PolicyConstitution) -> Dict[str, Any]:
        """LLM-based evaluation (production mode)."""
        prompt = f"""Analyze the current SDN-IoT defense metrics and policy constitution.

Current Metrics:
{json.dumps(metrics, indent=2)}

Current Constitution (version {constitution.version}):
{constitution.to_json()}

Identify weaknesses, inefficiencies, and improvement opportunities.
Output structured JSON with: issues, strengths, recommendations, overall_score."""

        response = self.llm_client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {"role": "system", "content": self.config.evaluator_system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.llm_temperature,
        )

        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return self._rule_based_evaluate(metrics, constitution)
