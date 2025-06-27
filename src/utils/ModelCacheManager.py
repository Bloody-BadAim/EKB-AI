#!/usr/bin/env python3
"""
Model Cache Manager for RAG System
Handles caching of embedding models and unstructured table detection models
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from io import BytesIO

logger = logging.getLogger(__name__)


class ModelCacheManager:
    """Manages local caching of ML models to avoid repeated downloads."""

    def __init__(self, cache_directory: str = "models_cache", enable_caching: bool = True):
        self.enable_caching = enable_caching
        self.cache_root = Path(cache_directory)

        if self.enable_caching:
            self._setup_cache_directories()
            self._setup_environment_variables()

    def _setup_cache_directories(self):
        """Create cache directory structure."""
        self.cache_root.mkdir(exist_ok=True)
        self.embeddings_cache = self.cache_root / "embeddings"
        self.unstructured_cache = self.cache_root / "unstructured"
        self.table_cache = self.cache_root / "table_models"
        self.torch_cache = self.cache_root / "torch"
        self.huggingface_cache = self.cache_root / "huggingface"

        for cache_dir in [self.embeddings_cache, self.unstructured_cache,
                          self.table_cache, self.torch_cache, self.huggingface_cache]:
            cache_dir.mkdir(exist_ok=True)

        logger.info(f"Model cache directories created at: {self.cache_root}")

    def _setup_environment_variables(self):
        """Set environment variables for model caching."""
        os.environ["UNSTRUCTURED_CACHE_DIR"] = str(self.unstructured_cache)
        os.environ["TRANSFORMERS_CACHE"] = str(self.table_cache)
        os.environ["HF_HOME"] = str(self.huggingface_cache)
        os.environ["HF_DATASETS_CACHE"] = str(self.huggingface_cache)
        os.environ["HF_MODULES_CACHE"] = str(self.huggingface_cache)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.huggingface_cache)
        os.environ["TORCH_HOME"] = str(self.torch_cache)
        os.environ["TORCH_HUB"] = str(self.torch_cache)
        os.environ["TIMM_CACHE_DIR"] = str(self.table_cache)

        if self.is_unstructured_models_cached():
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"

        logger.info("Environment variables set for model caching")

    def is_embedding_model_cached(self, model_name: str) -> bool:
        if not self.enable_caching:
            return False
        model_cache_path = self.embeddings_cache / model_name.replace("/", "_")
        return model_cache_path.exists() and len(list(model_cache_path.glob("*"))) > 0

    def is_unstructured_models_cached(self) -> bool:
        if not self.enable_caching:
            return False
        timm_cache = self.table_cache / "timm"
        transformers_cache = self.table_cache / "transformers"
        hf_cache = self.huggingface_cache
        cached = (
            (timm_cache.exists() and len(list(timm_cache.glob("*"))) > 0) or
            (transformers_cache.exists() and len(list(transformers_cache.glob("*"))) > 0) or
            (hf_cache.exists() and len(list(hf_cache.glob("*"))) > 0) or
            (self.unstructured_cache.exists() and len(list(self.unstructured_cache.glob("*"))) > 0)
        )
        return cached

    def get_embedding_cache_path(self, model_name: str) -> Optional[str]:
        if not self.enable_caching:
            return None
        model_cache_path = self.embeddings_cache / model_name.replace("/", "_")
        return str(model_cache_path)

    def cache_embedding_model(self, model_name: str) -> bool:
        if not self.enable_caching:
            return False
        try:
            from sentence_transformers import SentenceTransformer
            model_cache_path = self.get_embedding_cache_path(model_name)
            print(f"📥 Downloading embedding model: {model_name}")
            SentenceTransformer(model_name, cache_folder=model_cache_path)
            print(f"✅ Embedding model cached at: {model_cache_path}")
            return True
        except Exception as e:
            logger.error(f"Error caching embedding model {model_name}: {e}")
            print(f"❌ Failed to cache embedding model: {e}")
            return False

    def cache_unstructured_models(self) -> bool:
        if not self.enable_caching:
            return False
        try:
            print("📥 Pre-downloading specific models used by unstructured...")
            import timm
            print("Downloading timm/resnet18.a1_in1k model...")
            timm.create_model('resnet18', pretrained=True)

            from transformers import AutoModel, AutoTokenizer
            models_to_cache = [
                "microsoft/table-transformer-structure-recognition",
                "microsoft/table-transformer-detection"
            ]
            for model_name in models_to_cache:
                print(f"Downloading {model_name}...")
                AutoModel.from_pretrained(model_name, cache_dir=str(self.table_cache))
                AutoTokenizer.from_pretrained(model_name, cache_dir=str(self.table_cache))

            from unstructured.partition.pdf import partition_pdf
            dummy_pdf_content = self._create_dummy_pdf()
            with BytesIO(dummy_pdf_content) as dummy_stream:
                partition_pdf(
                    file=dummy_stream,
                    strategy="hi_res",
                    infer_table_structure=True,
                    extract_images=True,
                    extract_image_block_types=["Image", "Table"],
                    extract_image_block_to_payload=True,
                    model_name="yolox",
                )

            logger.info("✅ All table detection models cached successfully")
            return True
        except Exception as e:
            logger.error(f"Error caching unstructured models: {e}")
            return False

    def _create_dummy_pdf(self) -> bytes:
        return b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 85 >>
stream
BT
/F1 12 Tf
100 700 Td
(This is a test document for model caching) Tj
100 650 Td
(Table: Header1 | Header2) Tj
100 600 Td
(Row1: Data1 | Data2) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000206 00000 n 
trailer
<< /Size 5 /Root 1 0 R >>
startxref
340
%%EOF"""

    def preload_all_models(self, embedding_model_name: str) -> None:
        print("🔄 Checking model cache...")
        if not self.is_embedding_model_cached(embedding_model_name):
            print("⏳ Caching embedding models...")
            self.cache_embedding_model(embedding_model_name)
        if not self.is_unstructured_models_cached():
            print("⏳ Caching table detection models...")
            self.cache_unstructured_models()
        print("🎉 Model caching complete!")

    def clear_cache(self) -> bool:
        try:
            import shutil
            if self.cache_root.exists():
                shutil.rmtree(self.cache_root)
                print(f"🗑️ Model cache cleared: {self.cache_root}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
            return False

    def get_cache_size(self) -> Dict[str, float]:
        def get_dir_size(path: Path) -> float:
            if not path.exists():
                return 0.0
            total_size = 0
            for file_path in path.rglob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
            return total_size / (1024 * 1024)

        return {
            "embeddings": get_dir_size(self.embeddings_cache),
            "unstructured": get_dir_size(self.unstructured_cache),
            "table_models": get_dir_size(self.table_cache),
            "torch": get_dir_size(self.torch_cache),
            "huggingface": get_dir_size(self.huggingface_cache),
            "total": get_dir_size(self.cache_root)
        }

    def get_cache_info(self) -> Dict[str, Any]:
        cache_sizes = self.get_cache_size()
        return {
            "enabled": self.enable_caching,
            "cache_root": str(self.cache_root),
            "sizes_mb": cache_sizes,
            "directories": {
                "embeddings": str(self.embeddings_cache),
                "unstructured": str(self.unstructured_cache),
                "table_models": str(self.table_cache),
                "torch": str(self.torch_cache),
                "huggingface": str(self.huggingface_cache)
            }
        }
