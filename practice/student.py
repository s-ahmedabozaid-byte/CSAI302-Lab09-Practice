
"""Practice 9 - Sharded, Replicated Vector Store."""

import hashlib
from bisect import bisect_left
import numpy as np


class Unavailable(Exception):
    """Not enough live replicas to accept a write, or none to serve a read."""


class TransactionAborted(Exception):
    """A batch was rolled back; none of its documents were written."""


class ShardedVectorStore:
    """Consistent-hash placement, replication, quorum writes and vector search."""

    def __init__(
        self,
        nodes,
        dim: int,
        *,
        replication: int = 3,
        write_quorum: int = 2,
        vnodes: int = 64,
        capacity: int | None = None
    ):
        # Validate nodes
        try:
            nodes = list(nodes)
        except TypeError:
            raise ValueError("nodes must be an iterable of node names")

        if not nodes:
            raise ValueError("At least one node is required")

        if any(not isinstance(n, str) or not n.strip() for n in nodes):
            raise ValueError("Node names must be non-empty strings")

        if len(set(nodes)) != len(nodes):
            raise ValueError("Node names must be distinct")

        # Validate numeric parameters
        for name, value in (
            ("dim", dim),
            ("replication", replication),
            ("write_quorum", write_quorum),
            ("vnodes", vnodes)
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if not (1 <= write_quorum <= replication <= len(nodes)):
            raise ValueError("Invalid replication/write_quorum configuration")

        if capacity is not None:
            if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
                raise ValueError("capacity must be a non-negative integer or None")

        self.dim = dim
        self.replication = replication
        self.write_quorum = write_quorum
        self.vnodes = vnodes
        self.capacity = capacity

        self.nodes = {name: {} for name in nodes}
        self.status = {name: True for name in nodes}

        self._known_ids = set()
        self._version_counter = 0

        self._ring = []
        self._ring_hashes = []

        self._build_ring()

    # ----------------------------------------------------
    # Hashing and ring construction

    @staticmethod
    def _hash(value: str) -> int:
        digest = hashlib.blake2b(
            value.encode("utf-8"),
            digest_size=16
        ).digest()

        return int.from_bytes(digest, byteorder="big")

    def _build_ring(self):
        ring = []

        for node in self.nodes:
            for i in range(self.vnodes):
                token = f"{node}:{i}"
                ring.append((self._hash(token), node))

        ring.sort()

        self._ring = ring
        self._ring_hashes = [item[0] for item in ring]

    # ----------------------------------------------------
    # Validation

    def _validate_id(self, doc_id):
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty string")

    def _validate_vector(self, vector):
        try:
            arr = np.asarray(vector, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("Invalid vector")

        if arr.shape != (self.dim,):
            raise ValueError(f"Vector must have exactly {self.dim} dimensions")

        if not np.all(np.isfinite(arr)):
            raise ValueError("Vector must contain finite numbers")

        norm = float(np.linalg.norm(arr))

        if norm == 0:
            raise ValueError("Zero vectors are not allowed")

        return arr / norm

    # ----------------------------------------------------
    # Membership and placement

    def placement(self, doc_id: str) -> list[str]:
        self._validate_id(doc_id)

        if not self._ring:
            return []

        target = self._hash(doc_id)
        start = bisect_left(self._ring_hashes, target)

        selected = []
        seen = set()

        for offset in range(len(self._ring)):
            index = (start + offset) % len(self._ring)
            node = self._ring[index][1]

            if node not in seen:
                selected.append(node)
                seen.add(node)

            if len(selected) == self.replication:
                break

        return selected

    def live_nodes(self) -> list[str]:
        return sorted(
            name for name, is_up in self.status.items()
            if is_up
        )

    def fail(self, name: str) -> None:
        if name not in self.nodes:
            raise KeyError(name)

        self.status[name] = False

    # ----------------------------------------------------
    # Internal version helpers

    def _newest_record(self, doc_id, node_names=None):
        if node_names is None:
            node_names = self.nodes.keys()

        records = [
            self.nodes[node][doc_id]
            for node in node_names
            if node in self.nodes and doc_id in self.nodes[node]
        ]

        if not records:
            return None

        return max(records, key=lambda record: record["version"])

    def _record(self, vector, text, version):
        return {
            "vector": vector.copy(),
            "text": text,
            "version": version
        }

    # ----------------------------------------------------
    # Recovery and anti-entropy

    def recover(self, name: str) -> int:
        if name not in self.nodes:
            raise KeyError(name)

        self.status[name] = True

        repaired = 0

        for doc_id in sorted(self._known_ids):
            placement = self.placement(doc_id)

            if name not in placement:
                continue

            live_placement = [
                node for node in placement
                if self.status[node]
            ]

            newest = self._newest_record(doc_id, live_placement)

            if newest is None:
                continue

            for node in live_placement:
                current = self.nodes[node].get(doc_id)

                if (
                    current is None
                    or current["version"] < newest["version"]
                ):
                    self.nodes[node][doc_id] = self._record(
                        newest["vector"],
                        newest["text"],
                        newest["version"]
                    )
                    repaired += 1

        return repaired

    # ----------------------------------------------------
    # Rebalancing

    def _rebalance(self, latest_records):
        desired = {node: set() for node in self.nodes}

        for doc_id in self._known_ids:
            for node in self.placement(doc_id):
                desired[node].add(doc_id)

        written = 0

        for node in self.nodes:
            for doc_id in list(self.nodes[node]):
                if doc_id not in desired[node]:
                    del self.nodes[node][doc_id]

            for doc_id in desired[node]:
                record = latest_records.get(doc_id)

                if record is None:
                    continue

                current = self.nodes[node].get(doc_id)

                if (
                    current is None
                    or current["version"] < record["version"]
                ):
                    self.nodes[node][doc_id] = self._record(
                        record["vector"],
                        record["text"],
                        record["version"]
                    )
                    written += 1

        return written

    def add_node(self, name: str) -> int:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Node name must be a non-empty string")

        if name in self.nodes:
            raise ValueError("Node already exists")

        latest = {
            doc_id: self._newest_record(doc_id)
            for doc_id in self._known_ids
        }

        self.nodes[name] = {}
        self.status[name] = True

        self._build_ring()

        return self._rebalance(latest)

    def remove_node(self, name: str) -> int:
        if name not in self.nodes:
            raise KeyError(name)

        if len(self.nodes) - 1 < self.replication:
            raise ValueError("Cannot remove node: insufficient nodes for replication")

        latest = {
            doc_id: self._newest_record(doc_id)
            for doc_id in self._known_ids
        }

        del self.nodes[name]
        del self.status[name]

        self._build_ring()

        return self._rebalance(latest)

    # ----------------------------------------------------
    # Atomic writes and two-phase commit

    def upsert(self, doc_id: str, vector, text: str = "") -> list[str]:
        result = self.upsert_many([(doc_id, vector, text)])
        return result[doc_id]

    def upsert_many(self, items) -> dict[str, list[str]]:
        items = list(items)

        if not items:
            return {}

        validated = []
        seen_ids = set()

        # Validate the complete batch before doing anything.
        for item in items:
            try:
                doc_id, vector, text = item
            except (TypeError, ValueError):
                raise ValueError("Each item must contain doc_id, vector and text")

            self._validate_id(doc_id)

            if doc_id in seen_ids:
                raise ValueError("Duplicate document ID in batch")

            seen_ids.add(doc_id)

            normalized = self._validate_vector(vector)

            validated.append((doc_id, normalized, text))

        # Determine placements and check write quorum.
        placements = {}
        involved_nodes = set()

        for doc_id, vector, text in validated:
            target_nodes = self.placement(doc_id)

            live_targets = [
                node for node in target_nodes
                if self.status[node]
            ]

            if len(live_targets) < self.write_quorum:
                raise Unavailable(
                    f"Insufficient live replicas for {doc_id}"
                )

            placements[doc_id] = live_targets
            involved_nodes.update(live_targets)

        # Phase 1: prepare / vote.
        # Count only genuinely new document IDs.
        for node in involved_nodes:
            new_ids = {
                doc_id
                for doc_id, vector, text in validated
                if node in placements[doc_id]
                and doc_id not in self.nodes[node]
            }

            if (
                self.capacity is not None
                and len(self.nodes[node]) + len(new_ids) > self.capacity
            ):
                raise TransactionAborted(
                    f"Node {node} voted NO: capacity exceeded"
                )

        # Phase 2: commit.
        result = {}
        next_version = self._version_counter

        for doc_id, vector, text in validated:
            next_version += 1

            record = self._record(
                vector,
                text,
                next_version
            )

            written_nodes = placements[doc_id]

            for node in written_nodes:
                self.nodes[node][doc_id] = self._record(
                    record["vector"],
                    record["text"],
                    record["version"]
                )

            result[doc_id] = list(written_nodes)

        self._version_counter = next_version
        self._known_ids.update(seen_ids)

        return result

    # ----------------------------------------------------
    # Reads

    def get(self, doc_id: str):
        self._validate_id(doc_id)

        if doc_id not in self._known_ids:
            return None

        live_placement = [
            node for node in self.placement(doc_id)
            if self.status[node]
        ]

        newest = self._newest_record(doc_id, live_placement)

        if newest is None:
            raise Unavailable(
                f"No live replica available for {doc_id}"
            )

        return newest["text"]

    # ----------------------------------------------------
    # Scatter-gather cosine similarity search

    def search(self, query, k: int) -> dict:
        query_vector = self._validate_vector(query)

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise ValueError("k must be a positive integer")

        live = self.live_nodes()

        distances = 0
        gathered = {}

        # Scatter: ask each live node for its local top-k.
        for node in live:
            local_results = []

            for doc_id, record in self.nodes[node].items():
                score = float(
                    np.dot(query_vector, record["vector"])
                )

                distances += 1

                local_results.append(
                    (doc_id, score, record["version"])
                )

            local_results.sort(
                key=lambda item: (-item[1], item[0])
            )

            local_top_k = local_results[:k]

            # Gather: retain the newest version of each document.
            for doc_id, score, version in local_top_k:
                current = gathered.get(doc_id)

                if current is None or version > current[1]:
                    gathered[doc_id] = (score, version)

        # Merge unique document results.
        merged = [
            (doc_id, score)
            for doc_id, (score, version) in gathered.items()
        ]

        merged.sort(
            key=lambda item: (-item[1], item[0])
        )

        results = merged[:k]

        # Completeness means every known document has at least
        # one copy on a live node in its current placement.
        complete = True

        for doc_id in self._known_ids:
            available = any(
                self.status[node] and doc_id in self.nodes[node]
                for node in self.placement(doc_id)
            )

            if not available:
                complete = False
                break

        return {
            "results": results,
            "complete": complete,
            "nodes_asked": len(live),
            "distances": distances
        }

    # ----------------------------------------------------
    # Inspection

    def copies(self) -> dict[str, list[str]]:
        return {
            node: sorted(documents.keys())
            for node, documents in self.nodes.items()
        }
