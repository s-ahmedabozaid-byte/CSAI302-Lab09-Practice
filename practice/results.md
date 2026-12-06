# Lab 9 — Sharded and Replicated Vector Store

## 1. Overview

This project implements an in-memory sharded and replicated vector store using consistent hashing, write quorums, scatter-gather search, failure recovery, anti-entropy repair, and atomic batch writes using a two-phase commit approach.

The implementation was evaluated using the public tests, additional original tests, six required behavioral scenarios, and two experiments.

### Configuration

| Parameter | Value |
|---|---:|
| Number of documents | 2,000 |
| Vector dimension | 32 |
| Replication factor | 3 |
| Initial nodes | 5 |
| Queries | 40 |
| Search K | 10 |
| Virtual node configurations | 1, 16, 128 |
| HNSW ef values | 10, 50 |
| Random seed | 42 |

---

## 2. Required Behavioral Cases

### Case 1 — Placement and Adding a Node

Five documents were inserted into a store with five nodes and replication factor 3. A sixth node was then added.

**Placement before adding node6:**

| Document | Replica placement |
|---|---|
| doc1 | node5, node3, node1 |
| doc2 | node5, node2, node3 |
| doc3 | node2, node3, node1 |
| doc4 | node2, node3, node4 |
| doc5 | node2, node3, node4 |

**Placement after adding node6:**

| Document | Replica placement |
|---|---|
| doc1 | node5, node3, node1 |
| doc2 | node5, node6, node2 |
| doc3 | node2, node3, node1 |
| doc4 | node2, node3, node4 |
| doc5 | node2, node3, node4 |

**Observed outcome:** Only doc2 changed placement. The rebalance wrote one new replica copy.

This demonstrates that consistent hashing limits the amount of data movement when a new node joins the cluster.

### Case 2 — Search During Node Failures

Two situations were tested:

| Scenario | Search complete |
|---|---|
| One node failed | True |
| All replicas of doc0 failed | False |

**Observed outcome:** The search remained complete when one node failed because every document still had at least one live replica. When all replicas of a document were unavailable, the search correctly reported incomplete.

### Case 3 — Write With One Replica Down and Recovery

The document was initially written with text `Version 1`.

One replica was then failed, and the document was updated to `Version 2`.

| Step | Observed result |
|---|---|
| Failed node | node3 |
| Nodes receiving Version 2 | node1, node2 |
| Text before recovery | Version 2 |
| Copies repaired | 1 |
| Text after recovery | Version 2 |

**Observed outcome:** The write succeeded because two live replicas satisfied the write quorum. Recovery repaired the failed replica using the newest available version.

This demonstrates anti-entropy repair and version consistency after recovery.

### Case 4 — Write Unavailable Due to Quorum

Two replicas were failed before attempting a new write with a write quorum of 2.

**Observed exception:**

`Unavailable: Insufficient live replicas for quorum_doc`

**Copies after the failed write:**

| Node | Stored documents |
|---|---|
| node1 | None |
| node2 | None |
| node3 | None |

**Observed outcome:** The write was rejected and no data was written.

The quorum rule prevents a write from being acknowledged when the required number of replicas is unavailable. This protects the configured write guarantee.

### Case 5 — Atomic Batch Abort Due to Capacity

A store with three nodes, replication factor 3, and capacity 1 was used. A batch containing two new documents was submitted.

**Observed exception:**

`TransactionAborted: Node node3 voted NO: capacity exceeded`

**Copies after the aborted batch:**

| Node | Stored documents |
|---|---|
| node1 | None |
| node2 | None |
| node3 | None |

**Observed outcome:** The transaction was aborted during the voting phase. No node retained any document from the batch.

This confirms the all-or-nothing behavior of the two-phase commit implementation.

### Case 6 — CAP Behavior and Stale Reads

A store with three replicas and write quorum W = 1 was used.

The following sequence was executed:

1. Write `Old version` to all replicas.
2. Fail the second and third replicas.
3. Write `New version` to the only available replica. The write succeeds because W = 1.
4. Fail the replica containing the new version.
5. Recover one of the old replicas.
6. Perform a read and search.

**Observed result:**

| Property | Value |
|---|---|
| Placement | node2, node3, node1 |
| Live nodes | node3 |
| Returned text | Old version |
| Search complete | True |
| Search result | cap_doc |

**Analysis:**

The search reports `complete = True` because at least one live copy exists for the document. However, the live copy contains an old version.

This demonstrates that completeness is not the same as freshness or strong consistency.

With W = 1, a write can succeed on only one replica. If that replica becomes unavailable, the remaining replicas may contain older data.

The quorum intersection rule is:

**R + W > N**

Where:
- R is the read quorum.
- W is the write quorum.
- N is the replication factor.

For N = 3 and W = 1, a read quorum of R = 3 is required to satisfy the strict intersection condition.

If reads enforce a quorum and select the newest version among the responses, the read and write quorums must intersect. This prevents the stale-read sequence under the assumptions of the quorum model.

**Important implementation note:** The current `get` and `search` methods use available replicas rather than enforcing a configurable read quorum. Therefore, the R + W > N guarantee is not implemented by the current read API. It is the theoretical rule that would be required to prevent this behavior.

---

## 3. Experiment 1 — Consistent Hashing

The experiment used 2,000 documents, replication factor 3, and five initial nodes. One additional node was added for each virtual-node configuration.

The ideal movement fraction is:

1 / 6 = 16.67%

### 3.1 Data Movement

| Virtual Nodes | Moved Copies | Original Copies | Movement Fraction | Ideal Fraction |
|---:|---:|---:|---:|---:|
| 1 | 1,032 | 6,000 | 17.20% | 16.67% |
| 16 | 787 | 6,000 | 13.12% | 16.67% |
| 128 | 897 | 6,000 | 14.95% | 16.67% |

### 3.2 Per-Node Distribution

| Node | 1 Virtual Node | 16 Virtual Nodes | 128 Virtual Nodes |
|---|---:|---:|---:|
| node1 | 968 | 1,099 | 1,011 |
| node2 | 1,384 | 1,098 | 1,157 |
| node3 | 1,385 | 1,160 | 1,067 |
| node4 | 616 | 1,004 | 901 |
| node5 | 615 | 852 | 967 |
| node6 | 1,032 | 787 | 897 |
| **Mean** | **1,000** | **1,000** | **1,000** |
| **Standard deviation** | **314.49** | **136.81** | **91.98** |
| **Coefficient of variation** | **0.3145** | **0.1368** | **0.0920** |

### 3.3 Interpretation

The results show that virtual nodes improve load distribution across physical nodes.

With one virtual node, the coefficient of variation was 0.3145, indicating a relatively uneven distribution.

Increasing the number of virtual nodes to 128 reduced the coefficient of variation to 0.0920, producing the most balanced distribution in this experiment.

However, the lowest movement fraction occurred with 16 virtual nodes (13.12%), not 128.

Therefore, increasing the number of virtual nodes improves balance in this experiment, but does not guarantee the minimum data movement for every finite dataset.

---

## 4. Experiment 2 — Distributed HNSW vs Exact Search

The experiment used:
- 2,000 documents.
- 32-dimensional normalized vectors.
- Five live nodes.
- Replication factor 3.
- 40 queries.
- K = 10.
- HNSW ef values of 10 and 50.

One HNSW index was built per live node using that node's local documents.

The exact ground truth was obtained using the store's `search` method.

### 4.1 Results

| ef | Recall@10 | HNSW Traversal Distances / Query | Re-ranking Distances / Query | Total HNSW Distances / Query | Exact Distances / Query | Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.9275 | 711.98 | 25.25 | 737.23 | 6,000 | 87.71% |
| 50 | 0.9925 | 1,698.72 | 20.52 | 1,719.25 | 6,000 | 71.35% |

### 4.2 Interpretation

With ef = 10, HNSW achieved 92.75% Recall@10 while reducing the counted distance computations by 87.71% compared with exact store search.

With ef = 50, Recall@10 increased to 99.25%, but the number of distance computations also increased.

This demonstrates the trade-off between approximate search efficiency and retrieval accuracy.

The HNSW experiment counts both graph traversal distances and the additional re-ranking computations for unique candidates.

The exact store search counts comparisons across the physical replicas on all live nodes. Therefore, the distance reduction is an algorithmic operation-count comparison, not a direct wall-clock speedup measurement.

---

## 5. CAP Analysis

The store simulates node failures and unavailable replicas. During a partition-like failure, it must balance availability and consistency.

### Write behavior

The write quorum controls how many live replicas must accept a write.

- A higher write quorum improves the write guarantee but makes writes less available during failures.
- A lower write quorum allows writes to succeed with fewer live replicas but increases the possibility of divergent versions and stale reads.

### Read behavior

The current implementation reads from available replicas and selects the newest version among the copies it can see.

This improves availability, but it cannot guarantee freshness when the newest replica is unavailable.

### Quorum intersection

The rule R + W > N ensures that a successful read quorum intersects every successful write quorum, assuming the quorum protocol and version selection are correctly enforced.

The current implementation does not enforce a read quorum, so this guarantee is not provided by its read methods.

The stale-read scenario in Case 6 demonstrates this limitation.

---

## 6. Key Invariants

The implementation maintains the following invariants:

1. Every document has exactly `replication` distinct nodes in its placement.
2. Placement is stable and independent of node failure status.
3. A successful write is stored on the live nodes in the document's placement.
4. A write that cannot satisfy the configured quorum does not write any copy.
5. Batch writes are atomic: either every document in the batch is committed or none is.
6. Down nodes retain their stored data but do not participate in reads or writes.
7. Recovery repairs missing or outdated copies using the newest available version.
8. Every document appears at most once in merged search results.
9. Search completeness indicates whether every known document has at least one live copy; it does not guarantee freshness.

---

## 7. Known Simplifications

This project is an in-memory teaching simulator, not a production distributed database.

- No real networking or distributed processes are used.
- Failures are simulated by marking nodes unavailable.
- Node disks are retained during failures.
- There is no persistence or crash recovery across process restarts.
- Thread safety and concurrent transactions are not implemented.
- Deletes and hinted handoff are not supported.
- Read quorum enforcement is not implemented.
- HNSW measurements count distance computations rather than elapsed time.

---

## 8. Test Evidence

### Public Tests

Command:

`python practice\test_student.py`

Result:

`Ran 17 tests — OK`

All 17 public tests passed.

### Original Extra Tests

Command:

`python -u practice\test_extra.py`

Result:

`Ran 8 tests — OK`

The additional tests cover:
- Two consecutive node failures.
- Zero capacity.
- Updating an existing document at capacity.
- Recovery without changes.
- Invalid search query.
- Recovery of an unknown node.
- Empty batch.
- Empty document ID.

### Experiment Execution

Command:

`python -u experiment.py`

Result:

`EXPERIMENTS COMPLETED`

The experiment generated `experiment_results.json` successfully.

---

## 9. Conclusion

The implementation successfully demonstrates sharding, replication, consistent hashing, write quorum enforcement, scatter-gather vector search, anti-entropy repair, and atomic batch writes.

The experiments show that virtual nodes improve distribution balance and that HNSW can reduce distance computations while maintaining high Recall@10.

The failure scenarios also demonstrate an important distributed-systems limitation: a search can be complete in terms of document availability while still returning stale data.

This confirms that availability, completeness, and consistency are separate properties that must be considered when designing a distributed storage system.