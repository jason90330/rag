import os
import io
import hashlib
from pathlib import Path
from typing import Union, List, Dict, Any, Optional

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    VlmPipelineOptions,
    ApiVlmOptions,
    ResponseFormat,
    PdfPipelineOptions
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.chunking import HybridChunker

PARSED_DIR = Path("data_parsed")
PARSED_DIR.mkdir(exist_ok=True)

class SuryaOCREngine:
    """Docling VLM OCR Engine delegating page parsing to local Surya OCR 2 vLLM backend (port 8002)."""
    
    def __init__(
        self,
        vllm_url: str = "http://localhost:8002/v1/chat/completions",
        model_id: str = "datalab-to/surya-ocr-2",
        max_tokens: int = 4096
    ):
        self.vllm_url = os.getenv("VLLM_SURYA_URL", vllm_url)
        self.model_id = os.getenv("VLLM_SURYA_MODEL", model_id)
        self.max_tokens = max_tokens
        
        # Structure-aware HybridChunker
        self.chunker = HybridChunker(
            max_tokens=self.max_tokens,
            merge_peers=True,
            repeat_table_header=True
        )
        self.converter = self._init_converter()

    def _init_converter(self) -> DocumentConverter:
        """Configures Docling DocumentConverter with VLM Pipeline pointing to vLLM endpoint."""
        try:
            vlm_options = ApiVlmOptions(
                url=self.vllm_url,
                params={"model": self.model_id},
                prompt="Convert this document page into clean Markdown format with headers and tables intact.",
                response_format=ResponseFormat.MARKDOWN,
                temperature=0.0,
                timeout=60.0
            )
            pipeline_options = VlmPipelineOptions(
                vlm_options=vlm_options,
                enable_remote_services=True,
                generate_page_images=True
            )
            format_options = {
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=VlmPipeline,
                    pipeline_options=pipeline_options
                )
            }
            return DocumentConverter(format_options=format_options)
        except Exception as e:
            print(f"[SuryaOCR Warning] Failed to initialize VLM pipeline ({e}). Using standard converter.")
            return DocumentConverter()

    def convert_document(self, file_path: Union[str, Path]):
        """Converts a document (PDF, Image, text) into a Docling Document object."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
            
        try:
            result = self.converter.convert(path)
            return result.document
        except Exception as e:
            print(f"[SuryaOCR Warning] Docling VLM conversion failed/fallback: {e}")
            fallback_converter = DocumentConverter()
            return fallback_converter.convert(path).document

    def parse_file(self, file_path: Union[str, Path], force_reparse: bool = False) -> str:
        """Parses a file and returns clean Markdown text with caching."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Quick text check for plain text files
        if path.suffix.lower() in [".txt", ".md", ".json", ".csv", ".py", ".sh", ".yaml", ".yml"]:
            return path.read_text(encoding="utf-8", errors="ignore")

        file_stat = path.stat()
        cache_key = hashlib.md5(f"{path.name}_{file_stat.st_size}_{file_stat.st_mtime}".encode('utf-8')).hexdigest()
        cache_file = PARSED_DIR / f"{cache_key}.md"

        if cache_file.exists() and not force_reparse:
            print(f"[SuryaOCR] Using cached text for {path.name}")
            return cache_file.read_text(encoding="utf-8")

        print(f"[SuryaOCR] Parsing document '{path.name}' via Surya OCR 2 / Docling VLM...")
        doc = self.convert_document(path)
        markdown_text = doc.export_to_markdown()

        if markdown_text.strip():
            cache_file.write_text(markdown_text, encoding="utf-8")

        return markdown_text

    def chunk_document_structure_aware(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Converts document and returns structure-aware chunks."""
        path = Path(file_path)
        doc = self.convert_document(path)
        
        chunks = []
        doc_chunks = list(self.chunker.chunk(doc))
        
        for idx, chunk in enumerate(doc_chunks):
            headings = getattr(chunk.meta, "headings", []) or []
            page_numbers = getattr(chunk.meta, "doc_items", [])
            
            page_no = 1
            if page_numbers and hasattr(page_numbers[0], 'prov') and page_numbers[0].prov:
                page_no = page_numbers[0].prov[0].page_no
                
            chunk_text = chunk.text.strip()
            if not chunk_text:
                continue
                
            chunks.append({
                "chunk_id": f"{path.name}_chunk_{idx}",
                "text": chunk_text,
                "headings": headings,
                "page_number": page_no,
                "char_length": len(chunk_text)
            })
            
        print(f"[SuryaOCR] Created {len(chunks)} structure-aware chunks for '{path.name}'.")
        return chunks

# Global singleton OCR engine instance
_ocr_engine_instance = None

def get_ocr_engine() -> SuryaOCREngine:
    global _ocr_engine_instance
    if _ocr_engine_instance is None:
        _ocr_engine_instance = SuryaOCREngine()
    return _ocr_engine_instance
