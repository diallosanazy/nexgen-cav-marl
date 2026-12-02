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
    _nodes: dict
    _edges: dict  # Adjacency lists, one per node.
    _distances: dict  # Distances keyed by the sorted pair of device IDs.
    _max_connectivity_range: float 

    @property
    def max_connectivity_range(self) -> float:
        return self._max_connectivity_range


    """ add_node
    Creates a new node object and adds it to the nodes dictionary.
    Takes in a device_id, position, and transmission_loss_prob as arguments.
    returns True if the node was added successfully, 
    False if the node already exists in the nodes dictionary
    or if some other error occurred while adding the node.
    """
    def add_node(self, device_id, position, transmission_loss_prob) -> bool:
        if "->" in device_id:
            return False  # Reserved edge key separator
        if device_id in self._nodes:
            return False  # Node already exists
        new_device = Device(device_id, position, transmission_loss_prob)
        self._nodes[device_id] = new_device
        self._edges[device_id] = []
        return True

    """ add_edge
    Creates an edge between two devices in the network. Takes in two device_ids as arguments.
    returns True if the edge was added successfully,
    False if the edge already exists in the edges dictionary
    or if some other error occurred while adding the edge.
    It should naturally check if the edge id is flipped and if so, 
    it should not add the edge again.
    As well as if a device is in the network.
    """
    def add_edge(self, node_key1, node_key2) -> bool:
        if node_key1 not in self._nodes or node_key2 not in self._nodes:
            return False 
        elif node_key1 == node_key2:
            return False 
        elif node_key1 in self._edges[node_key2] or node_key2 in self._edges[node_key1]:
            return False  

        if self._l2(self._nodes[node_key1].get_position, self._nodes[node_key2].get_position) > self._max_connectivity_range:
            return False

        self._edges[node_key1].append(node_key2)
        self._edges[node_key2].append(node_key1) # Reflect that theyre connected neighbors
        self.update_distance(node_key1, node_key2) # log their distance
        return True
        
    """ update_distance
    Creates a unique key using the nodes if it doesn't already exist
    Combining the role of creating an entry of distance for the first time
    or updating a preexisting distance value
    uses a secret l2 aux function to determine the distances based on x-y positioning of devices
    as well as another secret function distance_key to generate the standardized unique id.
    """
    @staticmethod
    def _l2(d1, d2) -> float:
        return math.dist(d1, d2)

    @staticmethod
    def _distance_key(node_key1, node_key2) -> str:
        return "->".join(sorted((node_key1, node_key2)))

    def update_distance(self, node_key1, node_key2) -> bool:
        n1 = self._nodes[node_key1]
        n2 = self._nodes[node_key2]
        key = self._distance_key(node_key1, node_key2)

        if key not in self._distances and (node_key2 not in self._edges[node_key1]):
            return False # no connection
        
        self._distances[key] = self._l2(n1.get_position, n2.get_position)
        return True

    """
    Fetches a device from the list of nodes
    """
    def get_node(self, node_key) -> Device:
        return self._nodes[node_key]

    """
    Gets the list of all connections.
    I notice there is a problem, we don't know what devices these connections map to.
    May never use until the definition of this function changes.
    """
    def get_edges(self) -> dict: # This'll return the entire edge dictionary
        return self._edges

    """
    Returns the distance between two devices.
    """
    def get_distance(self, node_key1, node_key2) -> float:
        key = self._distance_key(node_key1, node_key2)
        if key not in self._distances:
            # Keep the existing sentinel for pairs without a cached distance.
            return -707

        return self._distances[key] 

    """
    Removes a connection between two devices.
    """
    def remove_edge(self, node_key1, node_key2) -> bool:
        edges = self._edges
        if node_key1 not in edges or node_key2 not in edges:
            return False
        elif node_key2 not in edges[node_key1] or node_key1 not in edges[node_key2]:
            return False # Edge not found in one or the other or both

        edges[node_key1].remove(node_key2)
        edges[node_key2].remove(node_key1)
        return True

    """
    This'll return a list of all the neighbors of a node
    """
    def neighbors(self, node_key) -> list: 
        if node_key not in self._edges:
            return [-1] # Kind of a flag for saying there is no node here. Which should never happen.

        return self._edges[node_key]

    """
    This'll return True if there is an edge between the two nodes, False otherwise
    """
    def has_edge(self, node_key1, node_key2) -> bool: 
        if node_key1 not in self._edges or node_key2 not in self._edges:
            return False
        if node_key2 not in self._edges[node_key1]:
            return False
        else:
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
            # New nodes start with no extra transmission loss for now.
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
