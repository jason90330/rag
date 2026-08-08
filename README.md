# High-Performance RAG Backend with Surya OCR 2, vLLM, Docling VLM & BGE-M3

A GPU-accelerated Retrieval-Augmented Generation (RAG) backend combining **Surya OCR 2**, **vLLM VLM Serving**, **Docling VLM Pipeline (`enable_remote_services=True`)**, **Structure-Aware Chunking (`HybridChunker`)**, **BGE-M3 Embeddings**, **Qdrant Vector Database**, **FastAPI + FastMCP Server**, and **Google Gemini Flash**.

---

## ⚡ System Architecture

```
  ┌─────────────────────────────────────────────────────────────┐
  │                    Document Ingestion                       │
  │                 (PDF, PNG, JPG, BMP, WebP)                  │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
  ┌──────────────────────────────▼──────────────────────────────┐
  │              vLLM OpenAI-Compatible Backend                │
  │         datalab-to/surya-ocr-2  (Port 8002)                 │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
  ┌──────────────────────────────▼──────────────────────────────┐
  │               Docling VLM Engine & Pipeline                 │
  │     (ApiVlmOptions -> DoclingDocument -> Markdown Export)    │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
  ┌──────────────────────────────▼──────────────────────────────┐
  │             Structure-Aware HybridChunker                   │
  │    (Headings, Table Headers, Section Hierarchy Preserved)   │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
  ┌──────────────────────────────▼──────────────────────────────┐
  │        Qdrant Vector Database + BGE-M3 Embeddings           │
  │              (Port 6333 / Multi-Collection)                 │
  └─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Key Features

1. 🦙 **Surya OCR 2 via vLLM (`run_vllm_surya.sh`)**: Serves `datalab-to/surya-ocr-2` on port `8002` with `--compilation-config '{"cudagraph_mode": "none"}'` and `--limit-mm-per-prompt '{"image": 1, "video": 0}'`.
2. 📄 **Docling VLM Engine (`docling_ocr_engine.py`)**: Uses IBM Docling `VlmPipeline` + `ApiVlmOptions` with `enable_remote_services=True` delegating visual OCR parsing to the local Surya OCR 2 vLLM backend.
3. 🧠 **BGE-M3 Embeddings**: High-precision 1024-dimensional dense semantic vectors (`BAAI/bge-m3`) running on GPU.
4. 📝 **Clean Markdown Export**: Preserves document structure, headings, layout, and tables in Markdown format.
5. 🧩 **Structure-Aware Chunking (`HybridChunker`)**: Preserves heading hierarchies and table headers across chunk boundaries.
6. 📦 **Dual REST API & FastMCP Server (`mcp_server.py`)**: Port `8005` offering REST endpoints and Model Context Protocol support.

---

## 🚀 Quick Start

### 1. Launch Surya OCR 2 on vLLM (Port 8002)
```bash
./run_vllm_surya.sh
```
*Serves `datalab-to/surya-ocr-2` at `http://localhost:8002/v1/chat/completions`.*

### 2. Launch the MCP & REST RAG Server (Port 8005)
```bash
./run_server.sh
```

### 3. Check System Health
```bash
curl http://localhost:8005/api/health
```

---

## 🛠️ Usage & Query Methods

### Method 1: CLI (`rag.py`)

```bash
# 1. Ingest document with Surya OCR 2 + Structure-Aware Chunking
python rag.py ingest data/2010.11929v2_vit.pdf --collection paper

# 2. Query collection with BGE-M3 embeddings
python rag.py query "what is vision transformers architecture?" --collection paper

# 3. List vector collections
python rag.py collections

# 4. List documents in collection
python rag.py documents --collection paper
```

### Method 2: REST API

```bash
# Query collection via REST API
curl -X POST "http://localhost:8005/api/collections/paper/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "what is vision transformers architecture?"}'
```

### Method 3: Python API

```python
from rag_engine import get_rag_engine

rag = get_rag_engine()

# Ingest document
rag.ingest_file(collection_name="paper", file_path="data/2010.11929v2_vit.pdf")

# Query collection
result = rag.query_collection(collection_name="paper", query_str="what is vision transformers architecture?")
print(result["answer"])
```

---

## 🤖 Connecting to Open WebUI

1. Open **Open WebUI** (`http://localhost:3000`).
2. Go to **Workspace -> Tools -> + Create Tool**.
3. Paste the contents of [`openwebui_rag_tool.py`](file:///home/jason/Project/rag/openwebui_rag_tool.py).
4. Save. Custom tools are available in chat sessions for multi-collection CRUD and RAG search.

---

## 🔌 Connecting to MCP Clients (Claude Desktop, Cursor)

Add to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "surya-rag-server": {
      "command": "/home/jason/anaconda3/envs/py310/bin/python",
      "args": [
        "/home/jason/Project/rag/mcp_server.py"
      ],
      "env": {
        "GEMINI_API_KEY": "your_gemini_api_key_here",
        "QDRANT_HOST": "localhost",
        "QDRANT_PORT": "6333"
      }
    }
  }
}
```
