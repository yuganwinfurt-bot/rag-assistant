"""Verify registered snapshots against the configured local store before reporting success."""
import json
from pathlib import Path

def snapshot_path(row, upload_dir):
    recorded = Path(row["stored_path"])
    current = Path(upload_dir) / row["knowledge_base_id"] / recorded.name
    # A moved project keeps document IDs/filenames; prefer its current data directory.
    return current if current.is_file() else recorded

def vectors_present(collection, knowledge_base_id, document_id, vector_ids, chunk_count):
    if len(vector_ids) != chunk_count or not vector_ids or len(set(vector_ids)) != len(vector_ids):
        return False
    found = set()
    for start in range(0, len(vector_ids), 128):
        result = collection.get(ids=vector_ids[start:start + 128], include=["metadatas"])
        for vector_id, metadata in zip(result.get("ids") or [], result.get("metadatas") or []):
            if not metadata or metadata.get("knowledge_base_id") != knowledge_base_id or metadata.get("document_id") != document_id:
                return False
            found.add(vector_id)
    return found == set(vector_ids)
