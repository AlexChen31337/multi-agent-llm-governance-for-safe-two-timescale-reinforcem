"""Controller queue and workload model for SDN control plane coupling."""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ControllerState:
    """State of the SDN controller at a given timestep."""
    queue_depth: int = 0
    queue_capacity: int = 500
    processing_rate: float = 100.0  # packets per timestep
    flow_mod_count: int = 0
    stats_request_count: int = 0
    avg_processing_delay_ms: float = 1.0
    backlog_history: List[int] = field(default_factory=list)

    @property
    def queue_utilization(self) -> float:
        return self.queue_depth / max(self.queue_capacity, 1)

    @property
    def is_overloaded(self) -> bool:
        return self.queue_utilization > 0.9


class ControllerModel:
    """
    Models the SDN control plane's queue dynamics and processing constraints.
    
    Simulates how mitigation actions impact controller workload, including:
    - Flow rule installation delays
    - Queue dynamics under different action types
    - Processing overhead for statistics collection
    """

    def __init__(self, capacity: int = 500, processing_rate: float = 100.0):
        self.state = ControllerState(
            queue_capacity=capacity,
            processing_rate=processing_rate,
        )
        self._flow_mod_overhead = {
            "allow": 0,        # No flow mod needed
            "rate_limit": 1,   # Install meter + flow
            "quarantine": 1,   # Install redirect flow
            "block": 1,        # Install drop flow
            "mirror": 2,       # Install mirror + analysis flow
        }

    def reset(self) -> ControllerState:
        """Reset controller state."""
        self.state = ControllerState(
            queue_capacity=self.state.queue_capacity,
            processing_rate=self.state.processing_rate,
        )
        return self.state

    def step(self, actions: Dict[str, str], flow_counts: Dict[str, int]) -> ControllerState:
        """
        Advance controller state given mitigation actions and flow counts.
        
        Args:
            actions: Dict mapping switch_id -> action type
            flow_counts: Dict mapping switch_id -> number of new flows
            
        Returns:
            Updated ControllerState
        """
        # Calculate new arrivals (flow mods from actions)
        flow_mods = sum(
            self._flow_mod_overhead.get(a, 1) * flow_counts.get(sid, 0)
            for sid, a in actions.items()
        )

        # Stats requests overhead (proportional to active switches)
        stats_requests = len(actions) * 2  # 2 stats per switch per step

        # Update queue
        arrivals = flow_mods + stats_requests
        processed = min(self.state.processing_rate, self.state.queue_depth + arrivals)
        self.state.queue_depth = max(0, self.state.queue_depth + arrivals - processed)
        self.state.queue_depth = min(self.state.queue_depth, self.state.queue_capacity)

        # Update counters
        self.state.flow_mod_count += flow_mods
        self.state.stats_request_count += stats_requests

        # Calculate processing delay (increases with queue depth)
        base_delay = 1.0
        congestion_factor = 1.0 + 3.0 * (self.state.queue_utilization ** 2)
        self.state.avg_processing_delay_ms = base_delay * congestion_factor

        # Track history
        self.state.backlog_history.append(self.state.queue_depth)
        if len(self.state.backlog_history) > 1000:
            self.state.backlog_history = self.state.backlog_history[-1000:]

        return self.state

    def get_rtt_inflation(self, base_rtt_ms: float = 10.0) -> float:
        """Calculate RTT inflation due to controller processing delays."""
        additional_delay = self.state.avg_processing_delay_ms - 1.0
        # Controller delay affects first-packet latency for new flows
        rtt_inflation = (2 * additional_delay) / base_rtt_ms
        return rtt_inflation

    def get_observation(self) -> np.ndarray:
        """Get controller state as observation vector."""
        return np.array([
            self.state.queue_utilization,
            float(self.state.is_overloaded),
            self.state.avg_processing_delay_ms / 10.0,  # normalized
            self.state.queue_depth / max(self.state.queue_capacity, 1),
            len(self.state.backlog_history[-100:]) / 100.0,  # recent activity
            np.mean(self.state.backlog_history[-10:]) / max(self.state.queue_capacity, 1)
            if self.state.backlog_history else 0.0,
        ], dtype=np.float32)
