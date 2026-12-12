"""Represent the vehicle network as a distance-limited, undirected graph.

Nodes stay available across frames while links reflect the current positions.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import math


@dataclass
class Device:
    device_id: str
    position: tuple  # x, y
    transmission_loss_prob: float

    @property
    def get_deviceid(self):
        return self.device_id

    @property
    def get_position(self) -> tuple:
        return self.position

    def update_position(self, new_position) -> None:
        self.position = new_position

    @property
    def get_transmission_loss(self) -> float:
        return self.transmission_loss_prob


@dataclass
class Topology:
    """Maintain devices and the distance-limited links between them."""

    _nodes: dict
    _edges: dict  # Adjacency lists, one per node.
    _distances: dict  # Distances keyed by the sorted pair of device IDs.
    _max_connectivity_range: float

    @property
    def max_connectivity_range(self) -> float:
        return self._max_connectivity_range


    def add_node(self, device_id, position, transmission_loss_prob) -> bool:
        """Add a device unless its ID is reserved or already present."""
        if "->" in device_id:
            return False
        if device_id in self._nodes:
            return False
        new_device = Device(device_id, position, transmission_loss_prob)
        self._nodes[device_id] = new_device
        self._edges[device_id] = []
        return True

    def add_edge(self, node_key1, node_key2) -> bool:
        """Connect two existing devices when they are within range."""
        if node_key1 not in self._nodes or node_key2 not in self._nodes:
            return False
        elif node_key1 == node_key2:
            return False
        elif node_key1 in self._edges[node_key2] or node_key2 in self._edges[node_key1]:
            return False

        if self._l2(self._nodes[node_key1].get_position, self._nodes[node_key2].get_position) > self._max_connectivity_range:
            return False

        self._edges[node_key1].append(node_key2)
        self._edges[node_key2].append(node_key1)
        self.update_distance(node_key1, node_key2)
        return True

    @staticmethod
    def _l2(d1, d2) -> float:
        """Return the Euclidean distance between two positions."""
        return math.dist(d1, d2)

    @staticmethod
    def _distance_key(node_key1, node_key2) -> str:
        return "->".join(sorted((node_key1, node_key2)))

    def update_distance(self, node_key1, node_key2) -> bool:
        """Refresh a pair's cached distance, if it is linked or already cached."""
        n1 = self._nodes[node_key1]
        n2 = self._nodes[node_key2]
        key = self._distance_key(node_key1, node_key2)

        if key not in self._distances and (node_key2 not in self._edges[node_key1]):
            return False

        self._distances[key] = self._l2(n1.get_position, n2.get_position)
        return True

    def get_node(self, node_key) -> Device:
        """Return a device by its ID."""
        return self._nodes[node_key]

    def get_edges(self) -> dict:
        """Return the adjacency mapping for all devices."""
        return self._edges

    def get_distance(self, node_key1, node_key2) -> float:
        """Return a cached distance, or -707 when no distance is recorded."""
        key = self._distance_key(node_key1, node_key2)
        if key not in self._distances:
            # Keep the existing sentinel for pairs without a cached distance.
            return -707

        return self._distances[key]

    def remove_edge(self, node_key1, node_key2) -> bool:
        """Remove an existing undirected link."""
        edges = self._edges
        if node_key1 not in edges or node_key2 not in edges:
            return False
        elif node_key2 not in edges[node_key1] or node_key1 not in edges[node_key2]:
            return False

        edges[node_key1].remove(node_key2)
        edges[node_key2].remove(node_key1)
        return True

    def neighbors(self, node_key) -> list:
        """Return a device's neighbors, or [-1] if the device is unknown."""
        if node_key not in self._edges:
            return [-1]

        return self._edges[node_key]

    def has_edge(self, node_key1, node_key2) -> bool:
        """Return whether two known devices share a link."""
        if node_key1 not in self._edges or node_key2 not in self._edges:
            return False
        if node_key2 not in self._edges[node_key1]:
            return False
        return True

    # The adapter converts Waymo records; this method only receives positions.
    def apply_positions(
        self,
        timestamp_ms: int,
        positions: Mapping[str, tuple[float, float]],
    ) -> bool:
        # Keep node IDs stable, but rebuild links from the vehicles in this frame.
        if timestamp_ms < 0:
            raise ValueError("timestamp_ms must be non-negative")
        if (
            not math.isfinite(self._max_connectivity_range)
            or self._max_connectivity_range < 0
        ):
            raise ValueError("connectivity range must be finite and non-negative")

        for device_id, position in positions.items():
            if "->" in device_id:
                raise ValueError("device IDs cannot contain '->'")
            if len(position) != 2 or not all(
                math.isfinite(coordinate) for coordinate in position
            ):
                raise ValueError(
                    f"{device_id}: position must contain two finite coordinates"
                )

        for device_id, position in positions.items():
            if device_id in self._nodes:
                self._nodes[device_id].update_position(position)
            # Waymo devices use zero per-device loss; packet loss is configured per hop.
            elif not self.add_node(device_id, position, 0.0):
                raise ValueError(f"could not add device {device_id}")

        # Keep old nodes, but clear their links until they show up again.
        for device_id in self._nodes:
            self._edges.setdefault(device_id, []).clear()
        self._distances.clear()

        active_ids = tuple(positions)
        for index, first_id in enumerate(active_ids):
            for second_id in active_ids[index + 1 :]:
                distance = self._l2(
                    positions[first_id],
                    positions[second_id],
                )
                if distance <= self._max_connectivity_range:
                    if not self.add_edge(first_id, second_id):
                        raise RuntimeError(
                            f"could not connect {first_id} and {second_id}"
                        )

        return True
