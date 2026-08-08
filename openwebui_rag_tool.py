"""
title: Surya RAG Collection & Document Manager
author: Antigravity RAG Team
description: Tool for Open WebUI with direct clickable Visual Dashboard link (http://localhost:8005), drag-and-drop web panel integration, multi-collection document ingestion, and RAG retrieval.
version: 2.5.0
"""

import httpx
from pathlib import Path
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

class Tools:
    class Valves(BaseModel):
        RAG_SERVER_URL: str = Field(
            default="http://host.docker.internal:8005",
            description="Base URL of the Surya OCR 2 RAG backend server."
        )
        DEFAULT_COLLECTION: str = Field(
            default="paper",
            description="Default target collection for document uploads and vector queries."
        )

    class UserValves(BaseModel):
        TARGET_COLLECTION: str = Field(
            default="paper",
            description="Collection selected by the user for active operations."
        )

    def __init__(self):
        self.valves = self.Valves()

    @property
    def val_url(self) -> str:
        return self.valves.RAG_SERVER_URL

    def _dashboard_footer(self) -> str:
        local_url = self.val_url.replace("host.docker.internal", "localhost")
        return f'\n\n---\n🎨 **Visual Drag & Drop Dashboard:** [🚀 Click Here to Open RAG Control Panel]({local_url})'

    async def get_rag_dashboard_link(self) -> str:
        """
        Get a direct clickable link & button to open the interactive RAG Visual Control Panel UI in your browser.
        :return: Clickable markdown link.
        """
        local_url = self.val_url.replace("host.docker.internal", "localhost")
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                res = await client.get(f"{self.val_url}/api/collections")
                cols = res.json().get("collections", []) if res.status_code == 200 else []
                col_info = ", ".join([f"`{c['name']}` ({c['points_count']} vectors)" for c in cols])
        except Exception:
            col_info = "Available"

        return (
            f"### 🎛️ Surya OCR 2 Visual RAG Dashboard\n\n"
            f"Click the link below to launch the interactive visual control panel for drag & drop uploads and collection management:\n\n"
            f"👉 **[🚀 Open RAG Visual Control Panel (http://localhost:8005)]({local_url})**\n\n"
            f"**Active Collections:** {col_info or 'None'}"
        )

    async def open_visual_rag_dashboard(self) -> str:
        """
        Alias for get_rag_dashboard_link. Direct link to open visual drag & drop RAG control panel.
        """
        return await self.get_rag_dashboard_link()

    async def list_rag_collections(self) -> str:
        """
        List all RAG index collections available in Qdrant with vector counts and health status.
        :return: Markdown summary of active collections with direct visual dashboard link.
        """
        local_url = self.val_url.replace("host.docker.internal", "localhost")
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.get(f"{self.val_url}/api/collections")
                if res.status_code != 200:
                    return f"Error listing collections: {res.text}"
                data = res.json()
                collections = data.get("collections", [])
                
                output = [
                    "### 📁 Active RAG Collections\n",
                    f"👉 **[🎨 Open Visual Control Center]({local_url})**\n"
                ]
                if not collections:
                    output.append("No index collections found in Qdrant.")
                else:
                    for col in collections:
                        output.append(f"- **{col['name']}**: {col['points_count']} vector points | Status: `{col['status']}`")
                return "\n".join(output) + self._dashboard_footer()
        except Exception as e:
            return f"Failed to connect to RAG server at {self.val_url}: {e}"

    async def create_rag_collection(self, collection_name: str) -> str:
        """
        Create a new RAG collection for storing document vectors.
        :param collection_name: Name of the collection to create (e.g. 'paper', 'finance_docs')
        :return: Confirmation message.
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.post(f"{self.val_url}/api/collections", json={"name": collection_name})
                if res.status_code != 200:
                    return f"Failed to create collection: {res.text}"
                return f"Successfully created RAG collection: `{collection_name}`" + self._dashboard_footer()
        except Exception as e:
            return f"Error creating collection: {e}"

    async def delete_rag_collection(self, collection_name: str) -> str:
        """
        Delete an existing RAG collection and remove all associated document vectors.
        :param collection_name: Name of the collection to delete.
        :return: Confirmation message.
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.delete(f"{self.val_url}/api/collections/{collection_name}")
                if res.status_code != 200:
                    return f"Failed to delete collection: {res.text}"
                return f"Successfully deleted RAG collection: `{collection_name}`" + self._dashboard_footer()
        except Exception as e:
            return f"Error deleting collection: {e}"

    async def list_collection_documents(self, collection_name: Optional[str] = None) -> str:
        """
        List all indexed documents within a specified collection (or default collection if unspecified).
        :param collection_name: Collection name to inspect (e.g. 'paper').
        :return: Markdown document list with document IDs and chunk counts.
        """
        col = collection_name or self.valves.DEFAULT_COLLECTION
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.get(f"{self.val_url}/api/collections/{col}/documents")
                if res.status_code != 200:
                    return f"Error fetching documents: {res.text}"
                data = res.json()
                docs = data.get("documents", [])
                if not docs:
                    return f"No documents stored in collection `{col}`." + self._dashboard_footer()
                
                output = [f"### Documents in `{col}`\n"]
                for d in docs:
                    output.append(f"- **{d['file_name']}** (Doc ID: `{d['doc_id']}`) | Chunks: {d['chunk_count']} | Timestamp: `{d['timestamp']}`")
                return "\n".join(output) + self._dashboard_footer()
        except Exception as e:
            return f"Error listing documents: {e}"

    async def upload_file_path_to_collection(self, file_path: str, collection_name: Optional[str] = None) -> str:
        """
        Upload and index a file (PDF, PNG, JPG, BMP, WebP, TXT) into a specific collection using Surya OCR 2 VLM and structure-aware chunking.
        :param file_path: Local file path to ingest (e.g. 'data/2010.11929v2_vit.pdf' or '/home/jason/file.pdf').
        :param collection_name: Target collection name (defaults to 'paper' or user valve setting if omitted).
        :return: Ingestion status and chunk counts.
        """
        col = collection_name or self.valves.DEFAULT_COLLECTION
        try:
            path = Path(file_path)
            if not path.exists():
                return f"Error: File path does not exist on host: `{file_path}`"

            async with httpx.AsyncClient(timeout=180.0) as client:
                with open(path, "rb") as f:
                    files = {"file": (path.name, f, "application/octet-stream")}
                    res = await client.post(f"{self.val_url}/api/collections/{col}/documents", files=files)

                if res.status_code != 200:
                    return f"Failed to upload document: {res.text}"

                data = res.json()
                if not data.get("success", False):
                    return f"Ingestion error: {data.get('error', 'Unknown error')}"

                return f"Successfully ingested `{path.name}` into collection `{col}`! Indexed {data.get('chunks_indexed', 1)} structure-aware chunks (Doc ID: `{data.get('doc_id')}`)." + self._dashboard_footer()
        except Exception as e:
            return f"Error uploading file: {e}"

    async def add_text_document(self, text_content: str, collection_name: Optional[str] = None, file_name: Optional[str] = "note.txt") -> str:
        """
        Add raw text or markdown content directly into a collection.
        :param text_content: Text body to index.
        :param collection_name: Target collection name (defaults to configured collection if omitted).
        :param file_name: Identifier filename for the note.
        :return: Indexing status.
        """
        col = collection_name or self.valves.DEFAULT_COLLECTION
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                payload = {"text": text_content, "file_name": file_name}
                res = await client.post(f"{self.val_url}/api/collections/{col}/documents", data=payload)
                if res.status_code != 200:
                    return f"Failed to index text document: {res.text}"
                data = res.json()
                return f"Indexed text snippet `{file_name}` in `{col}` (Doc ID: `{data.get('doc_id')}`)." + self._dashboard_footer()
        except Exception as e:
            return f"Error adding text document: {e}"

    async def delete_document(self, doc_id: str, collection_name: Optional[str] = None) -> str:
        """
        Delete a document by its doc_id or file_name from a specific collection.
        :param doc_id: Document ID or filename to delete.
        :param collection_name: Target collection name.
        :return: Deletion status message.
        """
        col = collection_name or self.valves.DEFAULT_COLLECTION
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.delete(f"{self.val_url}/api/collections/{col}/documents/{doc_id}")
                if res.status_code != 200:
                    return f"Failed to delete document: {res.text}"
                return f"Successfully deleted document `{doc_id}` from `{col}`." + self._dashboard_footer()
        except Exception as e:
            return f"Error deleting document: {e}"

    async def query_rag_collection(self, query: str, collection_name: Optional[str] = None) -> str:
        """
        Query a specific RAG collection using vector search and Gemini LLM.
        :param query: Natural language search query or question.
        :param collection_name: Name of collection to search (defaults to configured collection if omitted).
        :return: Synthesized answer with source citations.
        """
        col = collection_name or self.valves.DEFAULT_COLLECTION
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                res = await client.post(
                    f"{self.val_url}/api/collections/{col}/query",
                    json={"query": query, "similarity_top_k": 3}
                )
                if res.status_code != 200:
                    return f"Query failed: {res.text}"
                data = res.json()
                answer = data.get("answer", "No response generated.")
                sources = data.get("sources", [])
                
                output = [f"### Answer (Collection: `{col}`)\n", answer, "\n\n**Sources:**"]
                for s in sources:
                    output.append(f"- **{s['file_name']}** (Score: {s['score']:.4f})\n  > *{s['snippet']}*")
                return "\n".join(output) + self._dashboard_footer()
        except Exception as e:
            return f"Error querying RAG collection: {e}"
