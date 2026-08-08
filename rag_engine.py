import os
import uuid
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from dotenv import load_dotenv
import torch

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    Document
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore

from ocr_engine import get_ocr_engine
from vector_store import get_vector_store

load_dotenv()

class RAGEngine:
    def __init__(self):
        self.vector_store_mgr = get_vector_store()
        self.ocr_engine = get_ocr_engine()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._init_llama_index_settings()

    def _init_llama_index_settings(self):
        embed_url = os.getenv("EMBED_SERVER_URL", "http://localhost:8003/v1")
        embed_model = None
        
        # 1. Try vLLM Embedding Server on Port 8003
        try:
            import httpx
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{embed_url}/models")
                if resp.status_code == 200:
                    from llama_index.embeddings.openai import OpenAIEmbedding
                    print(f"[RAGEngine] Using vLLM Embedding server at {embed_url} (BAAI/bge-m3)...")
                    embed_model = OpenAIEmbedding(
                        model_name="BAAI/bge-m3",
                        api_base=embed_url,
                        api_key="EMPTY"
                    )
        except Exception as e:
            print(f"[RAGEngine] vLLM Embedding server at {embed_url} unreachable ({e}). Falling back to local HuggingFaceEmbedding.")

        # 2. Fallback to Local HuggingFaceEmbedding
        if embed_model is None:
            try:
                print(f"[RAGEngine] Loading local BGE-M3 embedding model on [{self.device.upper()}]...")
                embed_model = HuggingFaceEmbedding(
                    model_name="BAAI/bge-m3",
                    device=self.device
                )
            except Exception as e:
                print(f"[RAGEngine WARNING] Local BGE-M3 init error ({e}). Using CPU...")
                embed_model = HuggingFaceEmbedding(
                    model_name="BAAI/bge-m3",
                    device="cpu"
                )
        
        api_key = os.getenv("GEMINI_API_KEY")
        llm = None
        if api_key and not api_key.startswith("AIzaSyBTv_OSz"):
            try:
                print("[RAGEngine] Configuring Google Gemini 1.5 Flash LLM...")
                llm = GoogleGenAI(
                    model="models/gemini-1.5-flash",
                    api_key=api_key
                )
            except Exception as e:
                print(f"[RAGEngine WARNING] Gemini LLM init failed: {e}")
                
        if llm is None:
            from llama_index.core.llms.mock import MockLLM
            print("[RAGEngine WARNING] Using MockLLM fallback (set GEMINI_API_KEY in .env for real synthesis).")
            llm = MockLLM()
        
        Settings.embed_model = embed_model
        Settings.llm = llm
        Settings.chunk_size = 1024
        Settings.chunk_overlap = 128

    def _get_qdrant_index(self, collection_name: str) -> VectorStoreIndex:
        """Gets or creates a LlamaIndex VectorStoreIndex backed by Qdrant collection."""
        self.vector_store_mgr.create_collection(collection_name, vector_size=1024)
        
        vector_store = QdrantVectorStore(
            collection_name=collection_name,
            client=self.vector_store_mgr.client
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context
        )

    def ingest_file(self, collection_name: str, file_path: Union[str, Path], force_reparse: bool = False) -> Dict[str, Any]:
        """Parses document using Docling VLM + Surya OCR 2 backend with structure-aware chunking."""
        path = Path(file_path)
        print(f"[RAGEngine] Ingesting file '{path.name}' into collection '{collection_name}'...")
        
        doc_id = str(uuid.uuid4())
        timestamp = datetime.datetime.now().isoformat()

        try:
            structure_chunks = self.ocr_engine.chunk_document_structure_aware(path)
            if not structure_chunks:
                raw_text = self.ocr_engine.parse_file(path, force_reparse=force_reparse)
                if not raw_text.strip():
                    return {"success": False, "error": f"No content extracted from {path.name}", "doc_id": None}
                structure_chunks = [{"chunk_id": f"{path.name}_fallback", "text": raw_text, "headings": [], "page_number": 1}]
                
            documents = []
            for chunk_info in structure_chunks:
                headings_str = " > ".join(chunk_info.get("headings", []))
                meta = {
                    "doc_id": doc_id,
                    "file_name": path.name,
                    "collection_name": collection_name,
                    "page_number": chunk_info.get("page_number", 1),
                    "headings": headings_str,
                    "timestamp": timestamp
                }
                documents.append(Document(text=chunk_info["text"], metadata=meta))
                
            index = self._get_qdrant_index(collection_name)
            index.insert_nodes(documents)
            
            print(f"[RAGEngine] Successfully indexed {len(documents)} structure-aware chunks for '{path.name}' in '{collection_name}'.")
            return {
                "success": True,
                "doc_id": doc_id,
                "file_name": path.name,
                "collection_name": collection_name,
                "chunks_indexed": len(documents),
                "timestamp": timestamp
            }
        except Exception as e:
            print(f"[RAGEngine Error] Document ingestion fallback: {e}")
            text_content = self.ocr_engine.parse_file(path, force_reparse=force_reparse)
            doc = Document(text=text_content, metadata={
                "doc_id": doc_id, "file_name": path.name, "collection_name": collection_name, "timestamp": timestamp
            })
            index = self._get_qdrant_index(collection_name)
            index.insert(doc)
            return {
                "success": True,
                "doc_id": doc_id,
                "file_name": path.name,
                "collection_name": collection_name,
                "chunks_indexed": 1,
                "timestamp": timestamp
            }

    def ingest_text(self, collection_name: str, text: str, file_name: str = "text_snippet.txt") -> Dict[str, Any]:
        """Ingests raw text directly into a collection."""
        if not text.strip():
            return {"success": False, "error": "Text content is empty", "doc_id": None}
            
        doc_id = str(uuid.uuid4())
        timestamp = datetime.datetime.now().isoformat()
        metadata = {
            "doc_id": doc_id,
            "file_name": file_name,
            "collection_name": collection_name,
            "timestamp": timestamp
        }
        
        document = Document(text=text, metadata=metadata)
        index = self._get_qdrant_index(collection_name)
        index.insert(document)
        
        return {
            "success": True,
            "doc_id": doc_id,
            "file_name": file_name,
            "collection_name": collection_name,
            "text_length": len(text),
            "timestamp": timestamp
        }

    def query_collection(self, collection_name: str, query_str: str, similarity_top_k: int = 3) -> Dict[str, Any]:
        """Executes RAG query over a specific Qdrant collection."""
        if not self.vector_store_mgr.collection_exists(collection_name):
            return {
                "answer": f"Collection '{collection_name}' does not exist.",
                "sources": [],
                "collection_name": collection_name
            }
            
        index = self._get_qdrant_index(collection_name)
        query_engine = index.as_query_engine(similarity_top_k=similarity_top_k)
        response = query_engine.query(query_str)
        
        sources = []
        for i, source_node in enumerate(response.source_nodes):
            meta = source_node.node.metadata or {}
            sources.append({
                "source_index": i + 1,
                "file_name": meta.get("file_name", "Unknown File"),
                "doc_id": meta.get("doc_id", "N/A"),
                "score": float(source_node.score) if source_node.score is not None else 0.0,
                "snippet": source_node.node.text.strip().replace("\n", " ")[:300]
            })
            
        return {
            "query": query_str,
            "answer": str(response),
            "sources": sources,
            "collection_name": collection_name
        }

    def query_all_collections(self, query_str: str, similarity_top_k: int = 3) -> Dict[str, Any]:
        """Queries across all collections in Qdrant."""
        collections = self.vector_store_mgr.list_collections()
        if not collections:
            return {
                "answer": "No vector collections currently exist in Qdrant.",
                "sources": [],
                "collections_queried": []
            }
            
        all_sources = []
        combined_answers = []
        
        for col in collections:
            col_name = col["name"]
            if col["points_count"] == 0:
                continue
            res = self.query_collection(col_name, query_str, similarity_top_k=similarity_top_k)
            if res.get("sources"):
                all_sources.extend(res["sources"])
                combined_answers.append(f"### Collection [{col_name}]\n{res['answer']}")
                
        if not combined_answers:
            return {
                "query": query_str,
                "answer": "No relevant documents found across any collection.",
                "sources": [],
                "collections_queried": [c["name"] for c in collections]
            }
            
        return {
            "query": query_str,
            "answer": "\n\n".join(combined_answers),
            "sources": sorted(all_sources, key=lambda x: x["score"], reverse=True)[:similarity_top_k * 2],
            "collections_queried": [c["name"] for c in collections]
        }

_rag_engine_instance = None

def get_rag_engine() -> RAGEngine:
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = RAGEngine()
    return _rag_engine_instance
