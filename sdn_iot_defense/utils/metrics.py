"""Performance metrics computation (Macro-F1, RTT, backlog, etc.)."""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class MetricsTracker:
    """Tracks metrics across episodes for evaluation."""
    episode_metrics: List[Dict[str, float]] = field(default_factory=list)
    window: int = 100

    def add(self, metrics: Dict[str, float]):
        """Add episode metrics."""
        self.episode_metrics.append(metrics)

    def get_rolling(self, key: str) -> float:
        """Get rolling average for a metric."""
        recent = self.episode_metrics[-self.window:]
        values = [m.get(key, 0) for m in recent]
        return np.mean(values) if values else 0.0

    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics over the rolling window."""
        recent = self.episode_metrics[-self.window:]
        if not recent:
            return {}

        summary = {}
        keys = set()
        for m in recent:
            keys.update(m.keys())

        for key in keys:
            values = [m.get(key, 0) for m in recent]
            summary[f"{key}_mean"] = np.mean(values)
            summary[f"{key}_std"] = np.std(values)
            summary[f"{key}_min"] = np.min(values)
            summary[f"{key}_max"] = np.max(values)

        return summary

    def get_worst_case_degradation(self, baseline: Dict[str, float]) -> float:
        """Compute worst-case performance degradation from baseline."""
        if not baseline or not self.episode_metrics:
            return 0.0

        worst = 0.0
        for key, baseline_val in baseline.items():
            if baseline_val <= 0:
                continue
            values = [m.get(key, 0) for m in self.episode_metrics[-self.window:]]
            if not values:
                continue
            min_val = min(values)
            degradation = max(0, (baseline_val - min_val) / baseline_val)
            worst = max(worst, degradation)

        return worst

    def reset(self):
        """Clear all tracked metrics."""
        self.episode_metrics.clear()


def compute_macro_f1(tp: int, fp: int, tn: int, fn: int) -> float:
    """Compute Macro-F1 from confusion matrix counts."""
    # Attack class F1
    precision_attack = tp / max(tp + fp, 1)
    recall_attack = tp / max(tp + fn, 1)
    f1_attack = 2 * precision_attack * recall_attack / max(precision_attack + recall_attack, 1e-8)

    # Benign class F1
    precision_benign = tn / max(tn + fn, 1)
    recall_benign = tn / max(tn + fp, 1)
    f1_benign = 2 * precision_benign * recall_benign / max(precision_benign + recall_benign, 1e-8)

    return (f1_attack + f1_benign) / 2.0
