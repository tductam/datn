"""Vector store conflict-handling tests."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.tools import vector_store


class _FakeClient:
    def __init__(self, collection):
        self.collection = collection
        self.call_count = 0

    def get_or_create_collection(self, **kwargs):
        self.call_count += 1
        if self.call_count == 1:
            raise Exception("Embedding function conflict: new: openai vs persisted: default")
        return self.collection


def test_get_collection_falls_back_on_embedding_conflict(monkeypatch):
    fake_collection = MagicMock()
    fake_collection.count.return_value = 0
    fake_client = _FakeClient(fake_collection)

    monkeypatch.setattr(vector_store, "_collection", None)
    monkeypatch.setattr(vector_store, "_client", None)
    monkeypatch.setattr(vector_store, "ensure_runtime_paths", lambda: None)
    monkeypatch.setattr(vector_store.chromadb, "PersistentClient", lambda path: fake_client)

    collection = vector_store.get_collection()

    assert collection is fake_collection
    assert fake_client.call_count == 2
