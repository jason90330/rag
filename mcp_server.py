import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from fastmcp import FastMCP

from vector_store import get_vector_store
from rag_engine import get_rag_engine
from ocr_engine import get_ocr_engine

# Initialize FastMCP server
mcp = FastMCP("Surya-RAG-Server", instructions="Model Context Protocol Server for Document RAG with Surya OCR 2 & Qdrant")

# Initialize FastAPI application
app = FastAPI(
    title="Surya OCR 2 + Qdrant RAG & MCP Server",
    description="Multi-collection RAG backend using Surya OCR 2, BGE-M3, Gemini Flash, Qdrant, and MCP tools.",
    version="2.0.0"
)

# Enable CORS for Open WebUI and external frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Surya OCR 2 RAG Control Center</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
            --card-bg: rgba(30, 41, 59, 0.7);
            --card-border: rgba(255, 255, 255, 0.1);
            --accent-purple: #8b5cf6;
            --accent-blue: #3b82f6;
            --accent-emerald: #10b981;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        body { background: var(--bg-gradient); color: var(--text-main); min-height: 100vh; padding: 2rem; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem; padding-bottom: 1rem; border-bottom: 1px solid var(--card-border); }
        h1 { font-size: 1.8rem; font-weight: 700; background: linear-gradient(90deg, #a78bfa, #60a5fa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .status-badge { display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.3); color: #34d399; padding: 0.4rem 0.8rem; borderRadius: 20px; font-size: 0.85rem; font-weight: 500; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }
        @media(max-width: 768px) { .grid { grid-template-columns: 1fr; } }
        .card { background: var(--card-bg); backdrop-filter: blur(12px); border: 1px solid var(--card-border); border-radius: 16px; padding: 1.5rem; box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
        .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }
        .card-title { font-size: 1.1rem; font-weight: 600; color: #cbd5e1; }
        .btn { background: linear-gradient(135deg, var(--accent-purple), var(--accent-blue)); color: white; border: none; padding: 0.6rem 1.2rem; border-radius: 8px; font-weight: 500; cursor: pointer; transition: all 0.2s ease; }
        .btn:hover { opacity: 0.9; transform: translateY(-1px); }
        .btn-danger { background: linear-gradient(135deg, #ef4444, #dc2626); }
        .btn-sm { padding: 0.3rem 0.6rem; font-size: 0.8rem; }
        select, input[type="text"] { width: 100%; background: rgba(15, 23, 42, 0.6); border: 1px solid var(--card-border); color: white; padding: 0.75rem; border-radius: 8px; margin-bottom: 1rem; outline: none; }
        select:focus, input[type="text"]:focus { border-color: var(--accent-purple); }
        .dropzone { border: 2px dashed rgba(139, 92, 246, 0.4); border-radius: 12px; padding: 2rem; text-align: center; background: rgba(139, 92, 246, 0.05); cursor: pointer; transition: all 0.2s ease; margin-bottom: 1rem; }
        .dropzone:hover { border-color: var(--accent-purple); background: rgba(139, 92, 246, 0.1); }
        .collection-list { display: flex; flex-direction: column; gap: 0.75rem; max-height: 250px; overflow-y: auto; }
        .collection-item { display: flex; justify-content: space-between; align-items: center; background: rgba(15, 23, 42, 0.5); padding: 0.8rem 1rem; border-radius: 8px; border: 1px solid var(--card-border); cursor: pointer; }
        .collection-item:hover { border-color: var(--accent-blue); }
        .collection-item.active { border-color: var(--accent-purple); background: rgba(139, 92, 246, 0.15); }
        .doc-item { display: flex; justify-content: space-between; align-items: center; padding: 0.6rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.9rem; }
        #queryResult { background: rgba(15, 23, 42, 0.8); border: 1px solid var(--card-border); padding: 1rem; border-radius: 8px; margin-top: 1rem; font-size: 0.95rem; white-space: pre-wrap; display: none; }
        .spinner { display: inline-block; width: 16px; height: 16px; border: 2px solid rgba(255,255,255,0.3); border-radius: 50%; border-top-color: #fff; animation: spin 0.8s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>Surya OCR 2 RAG Control Center</h1>
                <p style="color: var(--text-muted); font-size: 0.9rem; margin-top: 4px;">Visual Index Collection & Document Manager for Open WebUI</p>
            </div>
            <div class="status-badge" id="healthStatus">
                <div class="spinner"></div> Connecting...
            </div>
        </header>

        <div class="grid">
            <!-- Collection Management -->
            <div class="card">
                <div class="card-header">
                    <span class="card-title">📁 Vector Index Collections</span>
                    <button class="btn btn-sm" onclick="promptCreateCollection()">+ New Collection</button>
                </div>
                <div class="collection-list" id="collectionList">
                    <p style="color: var(--text-muted); text-align: center;">Loading collections...</p>
                </div>
            </div>

            <!-- Upload & Ingestion Zone -->
            <div class="card">
                <div class="card-header">
                    <span class="card-title">⚡ Visual Document Upload</span>
                </div>
                <label style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 4px; display: block;">Target Collection:</label>
                <select id="targetCollectionSelect"></select>

                <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                    <p style="font-weight: 500; margin-bottom: 4px;">📄 Drag & Drop Multiple Documents or Click to Upload</p>
                    <p style="color: var(--text-muted); font-size: 0.8rem;">Supports PDFs, Images (PNG/JPG), Markdown & TXT files via Surya OCR 2</p>
                    <input type="file" id="fileInput" multiple style="display: none;" onchange="handleFileUploads(this.files)">
                </div>
                <div id="uploadStatus" style="font-size: 0.85rem; text-align: center;"></div>
            </div>
        </div>

        <div class="grid">
            <!-- Collection Document Explorer -->
            <div class="card">
                <div class="card-header">
                    <span class="card-title">📚 Document Explorer: <span id="selectedCollectionName" style="color: var(--accent-purple);">Select collection</span></span>
                </div>
                <div id="documentList" style="max-height: 280px; overflow-y: auto;">
                    <p style="color: var(--text-muted); font-size: 0.9rem;">Select a collection above to view stored documents.</p>
                </div>
            </div>

            <!-- RAG Query Playground -->
            <div class="card">
                <div class="card-header">
                    <span class="card-title">🔍 Visual RAG Query Playground</span>
                </div>
                <input type="text" id="queryInput" placeholder="Ask a question about documents in this collection..." onkeydown="if(event.key==='Enter') runQuery()">
                <button class="btn" style="width: 100%;" onclick="runQuery()">Run RAG Query</button>
                <div id="queryResult"></div>
            </div>
        </div>
    </div>

    <script>
        let selectedCollection = 'paper';

        async function fetchHealth() {
            try {
                const res = await fetch('/api/health');
                const data = await res.json();
                document.getElementById('healthStatus').innerHTML = `● Server Online | Qdrant: ${data.qdrant_connected ? 'Green' : 'Offline'} | OCR: ${data.ocr_model}`;
            } catch(e) {
                document.getElementById('healthStatus').innerHTML = `⚠️ Backend Disconnected`;
            }
        }

        async function fetchCollections() {
            try {
                const res = await fetch('/api/collections');
                const data = await res.json();
                const collections = data.collections || [];
                
                const listEl = document.getElementById('collectionList');
                const selectEl = document.getElementById('targetCollectionSelect');
                listEl.innerHTML = '';
                selectEl.innerHTML = '';

                if (collections.length === 0) {
                    listEl.innerHTML = '<p style="color: var(--text-muted); text-align: center;">No collections found.</p>';
                    return;
                }

                collections.forEach(c => {
                    const activeClass = c.name === selectedCollection ? 'active' : '';
                    listEl.innerHTML += `
                        <div class="collection-item ${activeClass}" onclick="selectCollection('${c.name}')">
                            <div>
                                <strong>${c.name}</strong>
                                <span style="font-size: 0.8rem; color: var(--text-muted); margin-left: 8px;">${c.points_count} vectors</span>
                            </div>
                            <button class="btn btn-danger btn-sm" onclick="event.stopPropagation(); deleteCollection('${c.name}')">Delete</button>
                        </div>
                    `;

                    const option = document.createElement('option');
                    option.value = c.name;
                    option.textContent = `${c.name} (${c.points_count} vectors)`;
                    if(c.name === selectedCollection) option.selected = true;
                    selectEl.appendChild(option);
                });

                selectCollection(selectedCollection || collections[0].name);
            } catch(e) {
                console.error("Failed to load collections", e);
            }
        }

        function selectCollection(name) {
            selectedCollection = name;
            document.getElementById('selectedCollectionName').textContent = name;
            document.getElementById('targetCollectionSelect').value = name;
            fetchDocuments(name);
            fetchCollectionsUIHighlight();
        }

        function fetchCollectionsUIHighlight() {
            document.querySelectorAll('.collection-item').forEach(el => {
                if(el.textContent.includes(selectedCollection)) el.classList.add('active');
                else el.classList.remove('active');
            });
        }

        async function fetchDocuments(collectionName) {
            const docEl = document.getElementById('documentList');
            docEl.innerHTML = '<p style="color: var(--text-muted);"><span class="spinner"></span> Loading documents...</p>';
            try {
                const res = await fetch(`/api/collections/${encodeURIComponent(collectionName)}/documents`);
                if(!res.ok) { docEl.innerHTML = '<p style="color: var(--text-muted);">No documents found.</p>'; return; }
                const data = await res.json();
                const docs = data.documents || [];

                if(docs.length === 0) {
                    docEl.innerHTML = `<p style="color: var(--text-muted);">No documents stored in collection '${collectionName}'.</p>`;
                    return;
                }

                docEl.innerHTML = docs.map(d => `
                    <div class="doc-item">
                        <div style="overflow: hidden; text-overflow: ellipsis; padding-right: 8px;">
                            <strong style="color: #f8fafc;">📄 ${d.file_name}</strong>
                            <div style="font-size: 0.75rem; color: var(--text-muted);">${d.chunk_count} chunks | ID: <code>${d.doc_id}</code></div>
                        </div>
                        <button class="btn btn-danger btn-sm" style="flex-shrink: 0;" onclick="deleteDocument('${collectionName}', '${d.doc_id}')">🗑️ Delete</button>
                    </div>
                `).join('');
            } catch(e) {
                docEl.innerHTML = `<p style="color: #ef4444;">Error loading documents: ${e}</p>`;
            }
        }

        async function promptCreateCollection() {
            const name = prompt("Enter new index collection name:");
            if(!name) return;
            const res = await fetch('/api/collections', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({name: name})
            });
            if(res.ok) { fetchCollections(); }
            else { alert("Failed to create collection"); }
        }

        async function deleteCollection(name) {
            if(!confirm(`Are you sure you want to delete collection '${name}' and all its vectors?`)) return;
            const res = await fetch(`/api/collections/${encodeURIComponent(name)}`, { method: 'DELETE' });
            if(res.ok) { fetchCollections(); }
        }

        async function deleteDocument(collectionName, docId) {
            if(!confirm(`Delete document '${docId}' from collection '${collectionName}'?`)) return;
            const res = await fetch(`/api/collections/${encodeURIComponent(collectionName)}/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' });
            if(res.ok) { 
                fetchDocuments(collectionName); 
                fetchCollections(); 
            } else {
                alert("Failed to delete document.");
            }
        }

        async function handleFileUploads(files) {
            if(!files || files.length === 0) return;
            const targetCol = document.getElementById('targetCollectionSelect').value || selectedCollection || 'default';
            const uploadStatus = document.getElementById('uploadStatus');
            
            uploadStatus.innerHTML = `<div style="text-align: left; background: rgba(15,23,42,0.6); padding: 0.8rem; border-radius: 8px; border: 1px solid var(--card-border);">
                <strong style="color: var(--accent-purple);">⏳ Processing ${files.length} document(s) into '${targetCol}'...</strong>
                <div id="fileProgressList" style="margin-top: 6px; max-height: 140px; overflow-y: auto; font-size: 0.8rem;"></div>
            </div>`;
            
            const progressList = document.getElementById('fileProgressList');

            for (let i = 0; i < files.length; i++) {
                const file = files[i];
                const itemDiv = document.createElement('div');
                itemDiv.style.margin = "4px 0";
                itemDiv.innerHTML = `📄 ${file.name} - <span class="spinner"></span> Running Surya OCR 2...`;
                progressList.appendChild(itemDiv);

                const formData = new FormData();
                formData.append('file', file);

                try {
                    const res = await fetch(`/api/collections/${encodeURIComponent(targetCol)}/documents`, {
                        method: 'POST',
                        body: formData
                    });
                    const data = await res.json();
                    if (res.ok && data.success) {
                        itemDiv.innerHTML = `✅ <strong>${file.name}</strong> - Ingested (${data.chunks_indexed} chunks)`;
                        itemDiv.style.color = '#34d399';
                    } else {
                        itemDiv.innerHTML = `❌ <strong>${file.name}</strong> - Failed (${data.detail || data.error})`;
                        itemDiv.style.color = '#ef4444';
                    }
                } catch(e) {
                    itemDiv.innerHTML = `❌ <strong>${file.name}</strong> - Error: ${e}`;
                    itemDiv.style.color = '#ef4444';
                }
            }
            fetchCollections();
            fetchDocuments(targetCol);
        }

        async function runQuery() {
            const q = document.getElementById('queryInput').value;
            if(!q) return;
            const targetCol = selectedCollection || 'paper';
            const resEl = document.getElementById('queryResult');
            resEl.style.display = 'block';
            resEl.innerHTML = '<div class="spinner"></div> Performing vector search & LLM synthesis...';

            try {
                const res = await fetch(`/api/collections/${encodeURIComponent(targetCol)}/query`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({query: q, similarity_top_k: 3})
                });
                const data = await res.json();
                
                let html = `<strong>💡 Answer (Collection: ${targetCol}):</strong>\n${data.answer || 'No answer generated.'}\n\n<strong>📚 Sources:</strong>\n`;
                (data.sources || []).forEach(s => {
                    html += `- 📄 <strong>${s.file_name}</strong> (Score: ${s.score.toFixed(4)})\n  <em>"${s.snippet}"</em>\n`;
                });
                resEl.innerText = html;
            } catch(e) {
                resEl.innerText = `Query error: ${e}`;
            }
        }

        // Drag & drop handlers
        const dropzone = document.getElementById('dropzone');
        dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.style.borderColor = '#8b5cf6'; });
        dropzone.addEventListener('dragleave', () => { dropzone.style.borderColor = 'rgba(139, 92, 246, 0.4)'; });
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.style.borderColor = 'rgba(139, 92, 246, 0.4)';
            if(e.dataTransfer.files.length) handleFileUploads(e.dataTransfer.files);
        });

        fetchHealth();
        fetchCollections();
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse, summary="Visual RAG Management Dashboard")
def render_dashboard():
    return HTML_DASHBOARD

# Pydantic Schemas for REST API
class CreateCollectionRequest(BaseModel):
    name: str = Field(..., description="Name of the index collection to create")

class IngestTextRequest(BaseModel):
    text: str = Field(..., description="Raw text content to index")
    file_name: Optional[str] = Field("raw_input.txt", description="Identifier name for the text snippet")

class QueryRequest(BaseModel):
    query: str = Field(..., description="Query string for semantic search and QA")
    similarity_top_k: Optional[int] = Field(3, description="Number of top matching vector chunks to retrieve")

# -------------------------------------------------------------------
# MCP Tool Handlers
# -------------------------------------------------------------------
@mcp.tool()
def list_collections() -> List[Dict[str, Any]]:
    """List all vector index collections in Qdrant."""
    vector_mgr = get_vector_store()
    return vector_mgr.list_collections()

@mcp.tool()
def create_collection(name: str) -> Dict[str, Any]:
    """Create a new index collection in Qdrant."""
    vector_mgr = get_vector_store()
    success = vector_mgr.create_collection(name)
    return {"success": success, "collection_name": name}

@mcp.tool()
def delete_collection(name: str) -> Dict[str, Any]:
    """Delete an index collection and all stored vectors."""
    vector_mgr = get_vector_store()
    success = vector_mgr.delete_collection(name)
    return {"success": success, "collection_name": name}

@mcp.tool()
def list_documents(collection_name: str) -> List[Dict[str, Any]]:
    """List all indexed documents within a specific collection."""
    vector_mgr = get_vector_store()
    return vector_mgr.list_documents(collection_name)

@mcp.tool()
def upload_document(collection_name: str, file_path: str) -> Dict[str, Any]:
    """Upload and index a local file (PDF, Image, Text) into a collection using Surya OCR 2."""
    rag = get_rag_engine()
    path = Path(file_path)
    if not path.exists():
        return {"success": False, "error": f"File does not exist: {file_path}"}
    return rag.ingest_file(collection_name, path)

@mcp.tool()
def delete_document(collection_name: str, doc_id: str) -> Dict[str, Any]:
    """Delete a document by its doc_id or file_name from a collection."""
    vector_mgr = get_vector_store()
    success = vector_mgr.delete_document(collection_name, doc_id)
    return {"success": success, "collection_name": collection_name, "doc_id": doc_id}

@mcp.tool()
def query_collection(collection_name: str, query: str) -> Dict[str, Any]:
    """Perform semantic search and RAG question-answering over a collection."""
    rag = get_rag_engine()
    return rag.query_collection(collection_name, query)

@mcp.tool()
def ocr_file(file_path: str) -> Dict[str, Any]:
    """Run Surya OCR 2 on a file (PDF or Image) and return extracted Markdown text."""
    ocr = get_ocr_engine()
    path = Path(file_path)
    if not path.exists():
        return {"success": False, "error": f"File not found: {file_path}"}
    text = ocr.parse_file(path)
    return {"file_name": path.name, "extracted_text": text}

# -------------------------------------------------------------------
# REST API Endpoints
# -------------------------------------------------------------------
@app.get("/api/health", summary="Health check")
def health_check():
    vector_mgr = get_vector_store()
    ocr = get_ocr_engine()
    return {
        "status": "online",
        "qdrant_connected": vector_mgr.is_healthy(),
        "ocr_model": ocr.model_id,
        "vllm_url": ocr.vllm_url
    }

@app.get("/api/collections", summary="List collections")
def get_collections():
    vector_mgr = get_vector_store()
    return {"collections": vector_mgr.list_collections()}

@app.post("/api/collections", summary="Create a new collection")
def create_new_collection(req: CreateCollectionRequest):
    vector_mgr = get_vector_store()
    success = vector_mgr.create_collection(req.name)
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to create collection '{req.name}'")
    return {"message": f"Collection '{req.name}' created successfully.", "name": req.name}

@app.get("/api/collections/{collection_name}", summary="Get collection details")
def get_collection_details(collection_name: str):
    vector_mgr = get_vector_store()
    info = vector_mgr.get_collection_info(collection_name)
    if not info:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")
    docs = vector_mgr.list_documents(collection_name)
    info["documents"] = docs
    return info

@app.delete("/api/collections/{collection_name}", summary="Delete collection")
def delete_existing_collection(collection_name: str):
    vector_mgr = get_vector_store()
    success = vector_mgr.delete_collection(collection_name)
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to delete collection '{collection_name}'")
    return {"message": f"Collection '{collection_name}' deleted successfully."}

@app.get("/api/collections/{collection_name}/documents", summary="List documents in collection")
def list_collection_documents(collection_name: str):
    vector_mgr = get_vector_store()
    if not vector_mgr.collection_exists(collection_name):
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")
    docs = vector_mgr.list_documents(collection_name)
    return {"collection_name": collection_name, "documents": docs}

@app.post("/api/collections/{collection_name}/documents", summary="Upload & index document or text")
async def upload_document_to_collection(
    collection_name: str,
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    file_name: Optional[str] = Form(None)
):
    rag = get_rag_engine()
    
    if file:
        temp_file_path = UPLOAD_DIR / file.filename
        try:
            with temp_file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
                
            res = rag.ingest_file(collection_name, temp_file_path)
            return res
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to ingest file: {str(e)}")
        finally:
            if temp_file_path.exists():
                temp_file_path.unlink()
                
    elif text:
        fn = file_name or "uploaded_text.txt"
        res = rag.ingest_text(collection_name, text, file_name=fn)
        return res
    else:
        raise HTTPException(status_code=400, detail="Either 'file' or 'text' must be provided.")

@app.delete("/api/collections/{collection_name}/documents/{doc_id}", summary="Delete document from collection")
def delete_document_from_collection(collection_name: str, doc_id: str):
    vector_mgr = get_vector_store()
    success = vector_mgr.delete_document(collection_name, doc_id)
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to delete document '{doc_id}' from '{collection_name}'")
    return {"message": f"Document '{doc_id}' deleted from collection '{collection_name}'."}

@app.post("/api/collections/{collection_name}/query", summary="Query a specific collection")
def query_specific_collection(collection_name: str, req: QueryRequest):
    rag = get_rag_engine()
    res = rag.query_collection(collection_name, req.query, similarity_top_k=req.similarity_top_k or 3)
    return res

@app.post("/api/query", summary="Query across all collections")
def query_all(req: QueryRequest):
    rag = get_rag_engine()
    res = rag.query_all_collections(req.query, similarity_top_k=req.similarity_top_k or 3)
    return res

@app.post("/api/ocr", summary="Extract text from image/PDF using Surya OCR 2")
async def ocr_file_endpoint(file: UploadFile = File(...)):
    ocr = get_ocr_engine()
    temp_path = UPLOAD_DIR / file.filename
    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        text = ocr.parse_file(temp_path)
        return {"file_name": file.filename, "extracted_text": text}
    finally:
        if temp_path.exists():
            temp_path.unlink()

# Mount FastMCP HTTP/SSE app onto FastAPI
try:
    mcp_app = mcp.http_app()
    app.mount("/mcp", mcp_app)
except Exception as e:
    print(f"[Server Warning] FastMCP mount skipped or failed: {e}")

def main():
    port = int(os.getenv("RAG_PORT", "8005"))
    print(f"[Server] Starting Surya OCR 2 + Qdrant RAG REST & MCP Server on http://0.0.0.0:{port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()
