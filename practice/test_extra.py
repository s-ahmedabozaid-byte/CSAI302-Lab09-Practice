
"""Additional tests for Practice 9."""

import unittest
import numpy as np

from student import (
    ShardedVectorStore,
    Unavailable,
    TransactionAborted
)


class ExtraTests(unittest.TestCase):

    # 1. Two consecutive failures and recovery
    def test_two_consecutive_failures(self):
        store = ShardedVectorStore(
            ["n1", "n2", "n3", "n4", "n5"], 8
        )

        placement = store.placement("doc1")
        store.upsert("doc1", np.ones(8), "original")

        store.fail(placement[0])
        store.fail(placement[1])

        with self.assertRaises(Unavailable):
            store.upsert("doc1", np.arange(1, 9), "updated")

        self.assertEqual(store.get("doc1"), "original")

        store.recover(placement[0])
        store.upsert("doc1", np.arange(1, 9), "updated")

        self.assertEqual(store.get("doc1"), "updated")

    # 2. Zero capacity
    def test_zero_capacity(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8,
            replication=2,
            write_quorum=1,
            capacity=0
        )

        with self.assertRaises(TransactionAborted):
            store.upsert("doc1", np.ones(8), "test")

        self.assertEqual(
            store.copies(),
            {"a": [], "b": [], "c": []}
        )

    # 3. Updating existing document at capacity
    def test_update_existing_document_at_capacity(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8,
            replication=2,
            write_quorum=1,
            capacity=1
        )

        store.upsert("doc1", np.ones(8), "version 1")
        store.upsert(
            "doc1", np.arange(1, 9), "version 2"
        )

        self.assertEqual(store.get("doc1"), "version 2")

    # 4. Recover without changes
    def test_recover_without_changes(self):
        store = ShardedVectorStore(
            ["n1", "n2", "n3", "n4", "n5"], 8
        )

        store.upsert("doc1", np.ones(8), "hello")
        node = store.placement("doc1")[0]

        store.fail(node)

        self.assertEqual(store.recover(node), 0)
        self.assertEqual(store.get("doc1"), "hello")

    # 5. Invalid query vector
    def test_invalid_search_query(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8
        )

        with self.assertRaises(ValueError):
            store.search(np.zeros(8), 5)

    # 6. Unknown node recovery
    def test_recover_unknown_node(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8
        )

        with self.assertRaises(KeyError):
            store.recover("unknown")

    # 7. Empty batch
    def test_empty_batch(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8
        )

        self.assertEqual(store.upsert_many([]), {})
        self.assertEqual(
            store.copies(),
            {"a": [], "b": [], "c": []}
        )

    # 8. Invalid document ID
    def test_empty_document_id(self):
        store = ShardedVectorStore(
            ["a", "b", "c"], 8
        )

        with self.assertRaises(ValueError):
            store.upsert("", np.ones(8), "invalid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
