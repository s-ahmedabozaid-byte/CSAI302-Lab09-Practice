
"""Practice 9 experiments:
1. Consistent-hashing movement and balance for different vnode counts.
2. Distributed HNSW versus exact global cosine search.
"""

import json
import numpy as np

from practice.student import ShardedVectorStore
from vector_search import (
    HNSWIndex,
    make_dataset,
    recall_at_k,
)


# ------------------------------------------------------------
# Configuration

N_DOCS = 2000
DIM = 32
REPLICATION = 3
INITIAL_NODES = ["node1", "node2", "node3", "node4", "node5"]
VNODE_COUNTS = [1, 16, 128]

N_QUERIES = 40
K = 10
EF_VALUES = [10, 50]
SEED = 42


# ------------------------------------------------------------
# Experiment 1: Consistent hashing movement and balance

def run_sharding_experiment(doc_ids):
    results = []

    print("\n" + "=" * 72)
    print("EXPERIMENT 1: CONSISTENT HASHING")
    print("=" * 72)

    # Generate the same dataset for all vnode configurations.
    vectors = make_dataset(N_DOCS, DIM, seed=SEED)

    for vnode_count in VNODE_COUNTS:
        store = ShardedVectorStore(
            INITIAL_NODES,
            DIM,
            replication=REPLICATION,
            write_quorum=REPLICATION,
            vnodes=vnode_count,
        )

        for i, doc_id in enumerate(doc_ids):
            store.upsert(
                doc_id,
                vectors[i],
                f"Document {i}",
            )

        # Save old replica placements.
        old_placements = {
            doc_id: set(store.placement(doc_id))
            for doc_id in doc_ids
        }

        old_copy_count = N_DOCS * REPLICATION

        # Add one new node and rebalance.
        store.add_node("node6")

        # Count copies whose owners changed.
        moved_copies = 0

        for doc_id in doc_ids:
            new_placement = set(store.placement(doc_id))
            old_placement = old_placements[doc_id]

            moved_copies += len(old_placement - new_placement)

        movement_fraction = moved_copies / old_copy_count
        ideal_fraction = 1.0 / (len(INITIAL_NODES) + 1)

        # Count copies on every node after rebalancing.
        distribution = {
            node: len(documents)
            for node, documents in store.nodes.items()
        }

        counts = np.array(
            list(distribution.values()),
            dtype=float,
        )

        mean_count = float(np.mean(counts))
        std_count = float(np.std(counts))
        cv = std_count / mean_count if mean_count else 0.0

        result = {
            "vnodes": vnode_count,
            "moved_copies": moved_copies,
            "total_original_copies": old_copy_count,
            "movement_fraction": movement_fraction,
            "ideal_movement_fraction": ideal_fraction,
            "per_node_copies": distribution,
            "mean_copies_per_node": mean_count,
            "std_copies_per_node": std_count,
            "coefficient_of_variation": cv,
        }

        results.append(result)

        print(f"\nVirtual nodes: {vnode_count}")
        print(f"Moved copies: {moved_copies}/{old_copy_count}")
        print(f"Movement fraction: {movement_fraction:.4f}")
        print(f"Ideal movement fraction: {ideal_fraction:.4f}")
        print(f"Per-node copies: {distribution}")
        print(f"Mean copies/node: {mean_count:.2f}")
        print(f"Std deviation: {std_count:.2f}")
        print(f"Coefficient of variation: {cv:.4f}")

    return results


# ------------------------------------------------------------
# Experiment 2: Distributed HNSW versus exact store search

def run_hnsw_experiment(doc_ids):
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: DISTRIBUTED HNSW VS EXACT STORE SEARCH")
    print("=" * 72)

    # Build a store with all replicas populated.
    store = ShardedVectorStore(
        INITIAL_NODES,
        DIM,
        replication=REPLICATION,
        write_quorum=REPLICATION,
        vnodes=128,
    )

    data = make_dataset(N_DOCS, DIM, seed=SEED)

    for i, doc_id in enumerate(doc_ids):
        store.upsert(
            doc_id,
            data[i],
            f"Document {i}",
        )

    queries = make_dataset(
        N_QUERIES,
        DIM,
        seed=SEED + 1,
    )

    # Build one HNSW index per live node.
    indexes = {}
    node_doc_ids = {}

    print("\nBuilding one HNSW index per node...")

    for node in store.live_nodes():
        local_ids = sorted(store.nodes[node].keys())

        local_vectors = np.array(
            [
                store.nodes[node][doc_id]["vector"]
                for doc_id in local_ids
            ],
            dtype=np.float32,
        )

        index = HNSWIndex(
            DIM,
            M=12,
            ef_construction=80,
            seed=SEED,
        )

        index.build(local_vectors)

        indexes[node] = index
        node_doc_ids[node] = local_ids

        print(f"{node}: {len(local_ids)} documents indexed")

    # Exact ground truth from the ShardedVectorStore itself.
    exact_results = [
        store.search(query, K)
        for query in queries
    ]

    if not all(result["complete"] for result in exact_results):
        raise RuntimeError(
            "Exact search was incomplete during the experiment"
        )

    exact_distances_per_query = float(
        np.mean([
            result["distances"]
            for result in exact_results
        ])
    )

    results = []

    for ef in EF_VALUES:
        recalls = []
        rerank_distances = 0

        # Reset HNSW query counters after index construction.
        for index in indexes.values():
            index.distance_count = 0

        for query_number, query in enumerate(queries):
            candidates = {}

            # Search each node locally, then gather candidates.
            for node, index in indexes.items():
                local_results = index.search(
                    query,
                    K,
                    ef=ef,
                )

                local_ids = node_doc_ids[node]

                for local_index in local_results:
                    doc_id = local_ids[int(local_index)]

                    # A document may be replicated on multiple nodes.
                    # Re-score each unique document only once.
                    if doc_id not in candidates:
                        vector = store.nodes[node][doc_id]["vector"]
                        score = float(np.dot(query, vector))

                        candidates[doc_id] = score
                        rerank_distances += 1

            # Merge unique candidates from all nodes.
            ranked = sorted(
                candidates.items(),
                key=lambda item: (-item[1], item[0]),
            )

            found_ids = [
                int(doc_id.replace("doc_", ""))
                for doc_id, score in ranked[:K]
            ]

            truth_ids = [
                int(doc_id.replace("doc_", ""))
                for doc_id, score in exact_results[query_number]["results"]
            ]

            recalls.append(
                recall_at_k(found_ids, truth_ids)
            )

        # HNSW graph traversal distances.
        hnsw_distances = sum(
            index.distance_count
            for index in indexes.values()
        )

        # Include the extra dot products used to re-score unique candidates.
        total_hnsw_distances = hnsw_distances + rerank_distances

        avg_recall = float(np.mean(recalls))
        avg_hnsw_distances = hnsw_distances / N_QUERIES
        avg_rerank_distances = rerank_distances / N_QUERIES
        avg_total_distances = total_hnsw_distances / N_QUERIES

        distance_reduction = (
            1.0 - avg_total_distances / exact_distances_per_query
        )

        result = {
            "ef": ef,
            "recall_at_10": avg_recall,
            "hnsw_traversal_distances_per_query": avg_hnsw_distances,
            "rerank_distances_per_query": avg_rerank_distances,
            "distances_per_query": avg_total_distances,
            "exact_distances_per_query": exact_distances_per_query,
            "distance_reduction_fraction": distance_reduction,
        }

        results.append(result)

        print(f"\nef = {ef}")
        print(f"Recall@10: {avg_recall:.4f}")
        print(
            f"HNSW traversal distances/query: "
            f"{avg_hnsw_distances:.2f}"
        )
        print(
            f"Re-ranking distances/query: "
            f"{avg_rerank_distances:.2f}"
        )
        print(
            f"Total HNSW distances/query: "
            f"{avg_total_distances:.2f}"
        )
        print(
            f"Exact store.search distances/query: "
            f"{exact_distances_per_query:.2f}"
        )
        print(
            f"Distance reduction: "
            f"{100 * distance_reduction:.2f}%"
        )

    return results


# ------------------------------------------------------------
# Main

def main():
    doc_ids = [
        f"doc_{i}"
        for i in range(N_DOCS)
    ]

    sharding_results = run_sharding_experiment(doc_ids)
    hnsw_results = run_hnsw_experiment(doc_ids)

    output = {
        "configuration": {
            "documents": N_DOCS,
            "dimension": DIM,
            "replication": REPLICATION,
            "initial_nodes": len(INITIAL_NODES),
            "queries": N_QUERIES,
            "k": K,
            "seed": SEED,
        },
        "sharding_experiment": sharding_results,
        "hnsw_experiment": hnsw_results,
    }

    with open(
        "experiment_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=4,
        )

    print("\n" + "=" * 72)
    print("EXPERIMENTS COMPLETED")
    print("Results saved to experiment_results.json")
    print("=" * 72)


if __name__ == "__main__":
    main()
