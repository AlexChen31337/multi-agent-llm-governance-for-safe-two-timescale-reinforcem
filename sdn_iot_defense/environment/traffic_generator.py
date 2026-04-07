"""Heterogeneous IoT traffic generator for SDN simulation."""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum


class TrafficClass(Enum):
    BENIGN = "benign"
    DDOS_SYN_FLOOD = "ddos_syn_flood"
    DDOS_UDP_FLOOD = "ddos_udp_flood"
    PORT_SCAN = "port_scan"
    DNS_AMPLIFICATION = "dns_amplification"
    SLOWLORIS = "slowloris"


@dataclass
class Flow:
    """A network flow in the SDN environment."""
    flow_id: str
    src_host: str
    dst_host: str
    src_switch: int
    dst_switch: int
    traffic_class: TrafficClass
    packet_rate: float  # packets per second
    byte_rate: float    # bytes per second
    num_packets: int = 0
    start_time: float = 0.0
    duration: float = 1.0

    @property
    def is_malicious(self) -> bool:
        return self.traffic_class != TrafficClass.BENIGN

    def to_features(self) -> np.ndarray:
        """Convert flow to feature vector for RL agent observation."""
        class_onehot = np.zeros(len(TrafficClass))
        class_onehot[list(TrafficClass).index(self.traffic_class)] = 1.0

        return np.array([
            self.packet_rate / 10000.0,     # normalized packet rate
            self.byte_rate / 1000000.0,     # normalized byte rate
            float(self.is_malicious),        # label (for supervised baseline)
            self.duration,
            self.num_packets / 1000.0,
        ], dtype=np.float32)


class TrafficGenerator:
    """
    Generates heterogeneous IoT traffic patterns for SDN simulation.
    
    Supports:
    - Benign IoT traffic (sensor data, heartbeats, firmware updates)
    - Multiple attack types with configurable intensity
    - Per-switch traffic heterogeneity
    - Adversarial stress patterns for governance validation
    """

    def __init__(
        self,
        num_switches: int = 8,
        hosts_per_switch: int = 10,
        normal_rate: float = 0.7,
        attack_types: Optional[List[str]] = None,
        attack_intensity: float = 0.3,
        heterogeneity: float = 0.5,
        seed: Optional[int] = None,
    ):
        self.num_switches = num_switches
        self.hosts_per_switch = hosts_per_switch
        self.normal_rate = normal_rate
        self.attack_intensity = attack_intensity
        self.heterogeneity = heterogeneity
        self.rng = np.random.RandomState(seed)

        self.attack_types = attack_types or [
            "ddos_syn_flood", "ddos_udp_flood", "port_scan",
            "dns_amplification", "slowloris",
        ]

        # Per-switch traffic profile (some switches get more attacks)
        self._switch_profiles = self._generate_switch_profiles()

        self._flow_counter = 0

    def _generate_switch_profiles(self) -> Dict[int, Dict]:
        """Generate heterogeneous per-switch traffic profiles."""
        profiles = {}
        for i in range(self.num_switches):
            # Each switch has different base rates and attack susceptibility
            base_rate = self.rng.uniform(50, 200)  # flows per step
            attack_multiplier = self.rng.uniform(
                1.0 - self.heterogeneity,
                1.0 + self.heterogeneity
            )
            profiles[i] = {
                "base_rate": base_rate,
                "attack_multiplier": attack_multiplier,
                "preferred_attack": self.rng.choice(self.attack_types),
            }
        return profiles

    def generate_step(self, timestep: int, stress_mode: bool = False) -> Dict[int, List[Flow]]:
        """
        Generate traffic for one timestep across all switches.
        
        Args:
            timestep: Current timestep
            stress_mode: If True, generate adversarial stress patterns
            
        Returns:
            Dict mapping switch_id -> list of Flow objects
        """
        traffic = {}
        for switch_id in range(self.num_switches):
            profile = self._switch_profiles[switch_id]
            num_flows = int(profile["base_rate"])

            if stress_mode:
                # Stress mode: high intensity attacks
                attack_prob = min(0.8, self.attack_intensity * 2.0)
            else:
                # Normal mode: mix of benign and attack
                attack_prob = self.attack_intensity * profile["attack_multiplier"]

            flows = []
            for _ in range(num_flows):
                if self.rng.random() < attack_prob:
                    # Attack flow
                    attack_name = profile["preferred_attack"] if not stress_mode else self.rng.choice(self.attack_types)
                    tc = TrafficClass(attack_name)
                    flow = self._make_attack_flow(switch_id, tc, stress_mode)
                else:
                    # Benign flow
                    flow = self._make_benign_flow(switch_id)
                flows.append(flow)

            traffic[switch_id] = flows
        return traffic

    def _make_benign_flow(self, switch_id: int) -> Flow:
        """Generate a benign IoT flow."""
        self._flow_counter += 1
        src_idx = self.rng.randint(0, self.hosts_per_switch)
        dst_switch = self.rng.randint(0, self.num_switches)
        dst_idx = self.rng.randint(0, self.hosts_per_switch)

        return Flow(
            flow_id=f"f{self._flow_counter}",
            src_host=f"h{switch_id}_{src_idx}",
            dst_host=f"h{dst_switch}_{dst_idx}",
            src_switch=switch_id,
            dst_switch=dst_switch,
            traffic_class=TrafficClass.BENIGN,
            packet_rate=self.rng.uniform(1, 100),
            byte_rate=self.rng.uniform(100, 50000),
            num_packets=self.rng.randint(1, 50),
            duration=self.rng.uniform(0.1, 10.0),
        )

    def _make_attack_flow(self, switch_id: int, tc: TrafficClass, stress: bool) -> Flow:
        """Generate an attack flow."""
        self._flow_counter += 1
        intensity_mult = 3.0 if stress else 1.0

        rate_map = {
            TrafficClass.DDOS_SYN_FLOOD: (1000, 50000),
            TrafficClass.DDOS_UDP_FLOOD: (5000, 100000),
            TrafficClass.PORT_SCAN: (50, 500),
            TrafficClass.DNS_AMPLIFICATION: (2000, 80000),
            TrafficClass.SLOWLORIS: (1, 10),
        }
        low, high = rate_map.get(tc, (100, 1000))
        packet_rate = self.rng.uniform(low, high) * intensity_mult

        return Flow(
            flow_id=f"f{self._flow_counter}",
            src_host=f"h{switch_id}_{self.rng.randint(0, self.hosts_per_switch)}",
            dst_host=f"h{self.rng.randint(0, self.num_switches)}_0",
            src_switch=switch_id,
            dst_switch=self.rng.randint(0, self.num_switches),
            traffic_class=tc,
            packet_rate=packet_rate,
            byte_rate=packet_rate * self.rng.uniform(40, 1500),
            num_packets=self.rng.randint(10, 1000),
            duration=self.rng.uniform(0.01, 1.0),
        )

    def reset(self):
        """Reset generator state."""
        self._flow_counter = 0
        self._switch_profiles = self._generate_switch_profiles()
