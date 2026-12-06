
from practice.student import ShardedVectorStore, Unavailable, TransactionAborted

def make_store(nodes=None, quorum=2, capacity=None):
    return ShardedVectorStore(
        nodes or ["node1", "node2", "node3"],
        dim=2,
        replication=3,
        write_quorum=quorum,
        vnodes=16,
        capacity=capacity,
    )


def show(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Case 1: Placement before and after adding a node
show("CASE 1: PLACEMENT AND ADD NODE")

store = make_store(["node1", "node2", "node3", "node4", "node5"])

doc_ids = [f"doc{i}" for i in range(1, 6)]

for i, doc_id in enumerate(doc_ids):
    store.upsert(doc_id, [1, i + 1], f"Document {i + 1}")

before = {doc: store.placement(doc) for doc in doc_ids}
print("Before:", before)

moved = store.add_node("node6")

after = {doc: store.placement(doc) for doc in doc_ids}
print("After:", after)
print("Copies written during rebalance:", moved)


# Case 2: Search with one node down and all replicas down
show("CASE 2: SEARCH COMPLETENESS")

store = make_store(["node1", "node2", "node3", "node4", "node5"])

for i in range(5):
    store.upsert(f"doc{i}", [1, i + 1], f"Document {i}")

store.fail("node1")
one_down = store.search([1, 0], 3)
print("One node down:", one_down["complete"])

target = "doc0"
for node in store.placement(target):
    if node in store.live_nodes():
        store.fail(node)

all_down = store.search([1, 0], 3)
print("All replicas of doc0 down:", all_down["complete"])


# Case 3: Write with one replica down, then recover
show("CASE 3: WRITE AND RECOVERY")

store = make_store()

doc = "versioned_doc"
placement = store.placement(doc)

store.upsert(doc, [1, 0], "Version 1")
failed_node = placement[0]
store.fail(failed_node)

written = store.upsert(doc, [0, 1], "Version 2")
print("Failed node:", failed_node)
print("Nodes receiving version 2:", written)
print("Text before recovery:", store.get(doc))

repaired = store.recover(failed_node)
print("Copies repaired:", repaired)
print("Text after recovery:", store.get(doc))


# Case 4: Write unavailable because quorum is not met
show("CASE 4: WRITE UNAVAILABLE")

store = make_store()
doc = "quorum_doc"

for node in store.placement(doc)[:2]:
    store.fail(node)

try:
    store.upsert(doc, [1, 0], "Should not be written")
except Unavailable as exc:
    print("Unavailable raised:", str(exc))

print("Copies after failed write:", store.copies())


# Case 5: Atomic batch abort due to capacity
show("CASE 5: ATOMIC BATCH ABORT")

store = make_store(
    ["node1", "node2", "node3"],
    quorum=3,
    capacity=1,
)

try:
    store.upsert_many([
        ("batch_doc1", [1, 0], "First"),
        ("batch_doc2", [0, 1], "Second"),
    ])
except TransactionAborted as exc:
    print("TransactionAborted raised:", str(exc))

print("Copies after aborted batch:", store.copies())


# Case 6: Stale read when W < N
show("CASE 6: CAP AND STALE READ")

store = make_store(quorum=1)
doc = "cap_doc"
placement = store.placement(doc)

store.upsert(doc, [1, 0], "Old version")

# Keep only the first replica available.
store.fail(placement[1])
store.fail(placement[2])

# W=1: this write succeeds on the one available replica.
store.upsert(doc, [0, 1], "New version")

# Take the newest replica down and bring back an old replica.
store.fail(placement[0])
store.recover(placement[1])

print("Placement:", placement)
print("Live nodes:", store.live_nodes())
print("Returned text:", store.get(doc))

result = store.search([1, 0], 1)
print("Search complete:", result["complete"])
print("Search results:", result["results"])
