"""Logging utilities for the SDN-IoT defense framework."""

import logging
import json
from typing import Dict, Any, Optional
from datetime import datetime


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


class TrainingLogger:
    """Logger for training metrics and governance events."""

    def __init__(self, log_dir: Optional[str] = None):
        self.logger = setup_logger("sdn_iot_defense")
        self.log_dir = log_dir
        self._entries: list = []

    def log_episode(self, episode: int, metrics: Dict[str, float]):
        """Log episode metrics."""
        self.logger.info(
            f"Episode {episode}: "
            f"macro_f1={metrics.get('macro_f1', 0):.3f}, "
            f"ctrl_util={metrics.get('controller_utilization', 0):.1%}, "
            f"rtt_infl={metrics.get('rtt_inflation', 0):.3f}"
        )

    def log_governance(self, cycle: int, applied: bool, rationale: str = ""):
        """Log governance cycle result."""
        status = "APPLIED" if applied else "REJECTED"
        self.logger.info(
            f"Governance cycle {cycle}: {status}"
            + (f" — {rationale}" if rationale else "")
        )

    def log_safety_event(self, event: str, details: Dict[str, Any]):
        """Log a safety-related event."""
        self.logger.warning(f"Safety event: {event} — {json.dumps(details)}")
