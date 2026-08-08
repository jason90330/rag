import os
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest_models

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

class VectorStoreManager:
    def __init__(self, host: str = QDRANT_HOST, port: int = QDRANT_PORT):
        self.host = host
        self.port = port
        self.client = QdrantClient(host=self.host, port=self.port, check_compatibility=False)

    def is_healthy(self) -> bool:
        try:
            res = self.client.get_collections()
            return True
        except Exception:
            return False

    def list_collections(self) -> List[Dict[str, Any]]:
        """Returns a list of all collections with point counts."""
        collections_res = self.client.get_collections()
        result = []
        for col in collections_res.collections:
            info = self.client.get_collection(col.name)
            result.append({
                "name": col.name,
                "points_count": info.points_count,
                "indexed_vectors_count": getattr(info, "indexed_vectors_count", info.points_count),
                "status": str(info.status)
            })
        return result

    def create_collection(self, collection_name: str, vector_size: int = 1024) -> bool:
        """Creates a collection if it doesn't already exist."""
        try:
            if self.collection_exists(collection_name):
                print(f"[VectorStore] Collection '{collection_name}' already exists.")
                return True
                
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=rest_models.VectorParams(
                    size=vector_size,
                    distance=rest_models.Distance.COSINE
                )
            )
            print(f"[VectorStore] Created collection '{collection_name}'.")
            return True
        except Exception as e:
            print(f"[VectorStore] Error creating collection '{collection_name}': {e}")
            return False

    def collection_exists(self, collection_name: str) -> bool:
        try:
            return self.client.collection_exists(collection_name)
        except Exception:
            return False

    def delete_collection(self, collection_name: str) -> bool:
        """Deletes a collection."""
        try:
            if not self.collection_exists(collection_name):
                return True
            self.client.delete_collection(collection_name)
            print(f"[VectorStore] Deleted collection '{collection_name}'.")
            return True
        except Exception as e:
            print(f"[VectorStore] Error deleting collection '{collection_name}': {e}")
            return False

    def get_collection_info(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """Gets metadata for a specific collection."""
        try:
            if not self.collection_exists(collection_name):
                return None
            info = self.client.get_collection(collection_name)
            return {
                "name": collection_name,
                "points_count": info.points_count,
                "status": str(info.status),
                "vectors_count": getattr(info, "vectors_count", info.points_count)
            }
        except Exception as e:
            print(f"[VectorStore] Error getting info for '{collection_name}': {e}")
            return None

    def list_documents(self, collection_name: str) -> List[Dict[str, Any]]:
        """Lists all distinct indexed documents in a collection based on doc_id / file_name."""
        if not self.collection_exists(collection_name):
            return []
            
        try:
            # Scroll points to inspect payload metadata
            points, _ = self.client.scroll(
                collection_name=collection_name,
                limit=1000,
                with_payload=True,
                with_vectors=False
            )
            
            docs_map = {}
            for point in points:
                payload = point.payload or {}
                doc_id = payload.get("doc_id") or payload.get("file_name", str(point.id))
                file_name = payload.get("file_name", "Unknown")
                timestamp = payload.get("timestamp", "N/A")
                
                if doc_id not in docs_map:
                    docs_map[doc_id] = {
                        "doc_id": doc_id,
                        "file_name": file_name,
                        "timestamp": timestamp,
                        "chunk_count": 0
                    }
                docs_map[doc_id]["chunk_count"] += 1
                
            return list(docs_map.values())
        except Exception as e:
            print(f"[VectorStore] Error listing documents in '{collection_name}': {e}")
            return []

    def delete_document(self, collection_name: str, doc_id: str) -> bool:
        """Deletes all vector points associated with a specific doc_id or file_name from a collection."""
        if not self.collection_exists(collection_name):
            return False
            
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=rest_models.FilterSelector(
                    filter=rest_models.Filter(
                        should=[
                            rest_models.FieldCondition(key="doc_id", match=rest_models.MatchValue(value=doc_id)),
                            rest_models.FieldCondition(key="file_name", match=rest_models.MatchValue(value=doc_id)),
                            rest_models.FieldCondition(key="document_id", match=rest_models.MatchValue(value=doc_id)),
                            rest_models.FieldCondition(key="ref_doc_id", match=rest_models.MatchValue(value=doc_id))
                        ]
                    )
                )
            )
            print(f"[VectorStore] Deleted document '{doc_id}' from collection '{collection_name}'.")
            return True
        except Exception as e:
            print(f"[VectorStore] Error deleting document '{doc_id}' from '{collection_name}': {e}")
            return False

_vector_store_instance = None

def get_vector_store() -> VectorStoreManager:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStoreManager()
    return _vector_store_instance
