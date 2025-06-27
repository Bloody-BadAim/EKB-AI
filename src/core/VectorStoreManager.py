#!/usr/bin/env python3
"""
Streamlined VectorStoreManager focused on reliable multimodal content storage
"""

import os
import gc
import json
import re
import datetime
import hashlib
import pickle
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import numpy as np

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch import cuda
import torch

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.utils.SettingsManager import load_component_settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Streamlined VectorStore manager with multimodal content support."""

    def __init__(self, custom_settings: Optional[Dict[str, Any]] = None):
        """Initialize VectorStoreManager with multimodal support."""
        self.settings = load_component_settings("VectorStoreManager", custom_settings)

        # Initialize model cache manager if available
        if self.settings.get("enable_model_caching", True):
            try:
                from src.utils.ModelCacheManager import ModelCacheManager
                self.model_cache = ModelCacheManager(
                    cache_directory=self.settings.get("model_cache_directory", "models_cache"),
                    enable_caching=True
                )
                if self.settings.get("preload_models", False):
                    self.model_cache.preload_all_models(
                        self.settings.get("embeddings_model_path", "sentence-transformers/all-MiniLM-L6-v2")
                    )
                logger.info(f"Model caching enabled: {self.model_cache.cache_root}")
            except ImportError:
                logger.warning("ModelCacheManager not available, caching disabled")
                self.model_cache = None
        else:
            self.model_cache = None

        logger.info(f"VectorStoreManager initialized:")
        logger.info(f"  Device: {self.settings['device']}")
        logger.info(f"  Model caching: {'enabled' if self.model_cache else 'disabled'}")
        logger.info(f"  Extract images: {self.settings.get('extract_images', True)}")
        logger.info(f"  Include tables: {self.settings.get('include_tables', True)}")

        # Initialize document processor
        processor_settings = self.settings.copy()
        if self.model_cache:
            processor_settings["model_cache"] = self.model_cache
        self.document_processor = DocumentProcessor(processor_settings)
        self._setup_directories()

        self._embeddings_model = None

    def _setup_directories(self):
        """Setup required directories."""
        dirs_to_create = [
            self.settings["database_directory"],
            self.settings.get("cache_directory", "cache"),
        ]

        for dir_path in dirs_to_create:
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        """Get cached embeddings model."""
        if self._embeddings_model is None:
            model_kwargs = {"device": self.settings["device"]}

            encode_kwargs = {
                "batch_size": self.settings["batch_size"],
                "normalize_embeddings": self.settings.get("normalize_embeddings", True),
            }

            try:
                self._embeddings_model = HuggingFaceEmbeddings(
                    model_name=self.settings["embeddings_model_path"],
                    model_kwargs=model_kwargs,
                    encode_kwargs=encode_kwargs
                )
                logger.info(f"Embeddings model loaded on {self.settings['device']}")
            except Exception as e:
                logger.warning(f"Model loading failed: {e}, falling back to CPU")
                self._embeddings_model = HuggingFaceEmbeddings(
                    model_name=self.settings["embeddings_model_path"],
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"batch_size": 16}
                )

        return self._embeddings_model

    def create_vectorstore(self, name: str, pdf_files: List[UploadedFileMimic],
                           category: str = "default") -> str:
        """Create vectorstore with illegal document filtering."""
        start_time = time.time()

        # NEW: Add illegal document checking
        from src.data_access.FileHandler import FileHandler
        file_handler = FileHandler()

        # Filter out illegal documents first
        legal_files = file_handler.check_documents(pdf_files)

        if len(legal_files) != len(pdf_files):
            removed_count = len(pdf_files) - len(legal_files)
            logger.warning(f"⚠️ Removed {removed_count} potentially illegal files")

            # Log which files were removed
            illegal_files = [f for f in pdf_files if f not in legal_files]
            for illegal_file in illegal_files:
                logger.warning(f"  - Removed: {illegal_file.name}")

        # Continue with legal files only
        legal_files = [f for f in legal_files if f.name.lower().endswith('.pdf')]
        if not legal_files:
            raise ValueError("No legal PDF files to process")

        logger.info(f"Processing {len(legal_files)} legal PDF files")

        # Validate PDFs
        pdf_files = [f for f in legal_files if f.name.lower().endswith('.pdf')]
        if not pdf_files:
            raise ValueError("No PDF files provided")

        # Setup paths
        db_name = self._format_db_name(name)
        db_path = os.path.join(self.settings["database_directory"], category, db_name)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        logger.info(f"Creating multimodal vectorstore: {name}")
        logger.info(f"  Processing {len(pdf_files)} PDF files")
        logger.info(f"  Database path: {db_path}")

        # Process PDFs to get multimodal chunks
        chunks = self._process_files_to_chunks(pdf_files)
        if not chunks:
            raise ValueError("No chunks generated")

        # Create FAISS documents
        documents = self._create_documents(chunks)

        # Create or update FAISS index
        if os.path.exists(db_path):
            vectorstore = FAISS.load_local(db_path, self.get_embeddings_model(),
                                           allow_dangerous_deserialization=True)
            vectorstore.add_documents(documents)
            logger.info(f"Updated existing vectorstore with {len(documents)} new documents")
        else:
            vectorstore = FAISS.from_documents(documents, self.get_embeddings_model())
            logger.info(f"Created new vectorstore with {len(documents)} documents")

        # Save vectorstore
        vectorstore.save_local(db_path)

        # Save metadata and images separately
        self._save_metadata(db_path, pdf_files, chunks, start_time)

        processing_time = time.time() - start_time
        logger.info(f"Multimodal vectorstore created: {db_path}")
        logger.info(f"{len(chunks)} chunks processed in {processing_time:.2f}s")

        return db_path

    def _process_files_to_chunks(self, pdf_files: List[UploadedFileMimic]) -> List[Dict]:
        """Process PDF files into multimodal chunks."""
        logger.info(f"Processing {len(pdf_files)} PDFs with multimodal extraction...")

        all_chunks = []
        failed_files = []
        max_workers = min(self.settings.get("max_workers", 4), len(pdf_files))

        def process_file(file: UploadedFileMimic) -> List[Dict[str, Any]]:
            try:
                # Use DocumentProcessor
                result = self.document_processor.process_pdf(file)

                if not result.get("chunks"):
                    logger.warning(f"No chunks from {file.name}")
                    return []

                # Get chunks with tables and images
                processed_chunks = result["chunks"]

                enriched_chunks = []
                for chunk_idx, chunk in enumerate(processed_chunks):
                    # Ensure we have meaningful content
                    text = chunk.get("text", "").strip()
                    tables = chunk.get("tables", [])
                    images = chunk.get("images", [])

                    if not text and not tables and not images:
                        continue

                    # Create enriched chunk
                    enriched_chunk = {
                        "text": text,
                        "tables": tables,
                        "images": images,
                        "metadata": {
                            "source": file.name,
                            "chunk_index": chunk_idx,
                            "section": chunk.get("metadata", {}).get("section", ""),
                            "detected_language": result.get("metadata", {}).get("detected_language", "unknown"),
                            "has_tables": len(tables) > 0,
                            "has_images": len(images) > 0,
                            "table_count": len(tables),
                            "image_count": len(images),
                        }
                    }

                    enriched_chunks.append(enriched_chunk)

                logger.info(f"{file.name}: {len(enriched_chunks)} multimodal chunks")
                return enriched_chunks

            except Exception as e:
                logger.error(f"Failed processing {file.name}: {e}")
                failed_files.append(file.name)
                return []

        # Process files in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_file, f) for f in pdf_files]
            for future in as_completed(futures):
                chunks = future.result()
                all_chunks.extend(chunks)

        if failed_files:
            logger.warning(f"Failed files: {', '.join(failed_files)}")

        # Statistics
        total_tables = sum(len(c.get("tables", [])) for c in all_chunks)
        total_images = sum(len(c.get("images", [])) for c in all_chunks)
        chunks_with_tables = sum(1 for c in all_chunks if c.get("tables"))
        chunks_with_images = sum(1 for c in all_chunks if c.get("images"))

        logger.info(f"Multimodal extraction complete:")
        logger.info(f"  Total chunks: {len(all_chunks)}")
        logger.info(f"  Tables: {total_tables} (in {chunks_with_tables} chunks)")
        logger.info(f"  Images: {total_images} (in {chunks_with_images} chunks)")

        return all_chunks

    def _create_documents(self, chunks: List[Dict]) -> List[Document]:
        """Create FAISS documents with proper metadata serialization."""
        documents = []

        for chunk in chunks:
            # Create metadata that's JSON serializable
            metadata = chunk.get("metadata", {}).copy()

            # Add table and image metadata (store references, not full data)
            metadata["tables"] = self._serialize_tables(chunk.get("tables", []))
            metadata["images"] = self._serialize_images(chunk.get("images", []))

            # Ensure all metadata values are JSON serializable
            metadata = self._ensure_json_serializable(metadata)

            # Create document
            text_content = chunk.get("text", "")

            document = Document(
                page_content=text_content,
                metadata=metadata
            )
            documents.append(document)

        return documents

    def _serialize_tables(self, tables: List[Any]) -> List[Dict]:
        """Serialize tables for FAISS storage."""
        serialized_tables = []

        for table in tables:
            if isinstance(table, dict):
                serialized_table = {
                    "headers": table.get("headers", []),
                    "rows": table.get("rows", []),
                    "format": table.get("format", "unknown"),
                    "raw_text": table.get("raw_text", ""),
                }
            else:
                serialized_table = {
                    "headers": [],
                    "rows": [],
                    "format": "text",
                    "raw_text": str(table),
                }

            serialized_tables.append(serialized_table)

        return serialized_tables

    def _serialize_images(self, images: List[Any]) -> List[Dict]:
        """Serialize images with external storage references."""
        serialized_images = []

        for img_idx, image in enumerate(images):
            if isinstance(image, dict) and image.get("base64"):
                # Create image reference
                image_id = image.get("image_id", f"img_{len(serialized_images)}")

                serialized_image = {
                    "image_id": image_id,
                    "description": image.get("description", ""),
                    "page_number": image.get("page_number", "unknown"),
                    "type": "base64_ref",
                    "has_base64": True
                }

                # Store the actual base64 data separately
                if not hasattr(self, '_image_data_store'):
                    self._image_data_store = {}
                self._image_data_store[image_id] = image["base64"]

            else:
                serialized_image = {
                    "image_id": f"img_{len(serialized_images)}",
                    "description": str(image) if image else "",
                    "type": "description",
                    "has_base64": False
                }

            serialized_images.append(serialized_image)

        return serialized_images

    def _ensure_json_serializable(self, obj: Any) -> Any:
        """Ensure object is JSON serializable."""
        if isinstance(obj, dict):
            return {k: self._ensure_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._ensure_json_serializable(item) for item in obj]
        elif isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        else:
            return str(obj)

    def query_vectorstore(self, path: str, query: str, top_k: int = 5,
                          language_filter: str = None, auto_translate: bool = True) -> List[Dict]:
        """Query vectorstore and retrieve multimodal content."""
        logger.info(f"Querying vectorstore with multimodal retrieval...")

        # Load vectorstore
        vectorstore = FAISS.load_local(path, self.get_embeddings_model(),
                                       allow_dangerous_deserialization=True)

        # Search
        docs_with_scores = vectorstore.similarity_search_with_score(query, k=top_k)

        # Load image data store if exists
        self._load_image_data_store(path)

        # Apply language filter if specified
        if language_filter:
            docs_with_scores = [(doc, score) for doc, score in docs_with_scores
                                if doc.metadata.get("detected_language") == language_filter]

        # Process results with multimodal content
        results = []
        for doc, score in docs_with_scores:
            metadata = doc.metadata

            # Reconstruct tables (already properly serialized)
            tables = metadata.get("tables", [])

            # Reconstruct images with actual base64 data
            images = self._reconstruct_images(metadata.get("images", []))

            result = {
                "text": doc.page_content,
                "metadata": metadata,
                "score": float(score),
                "relevance": self._calculate_relevance(doc.page_content, query, metadata),
                "tables": tables,
                "images": images,
                "has_tables": len(tables) > 0,
                "has_images": len(images) > 0,
                "document_language": metadata.get("detected_language", "unknown")
            }

            results.append(result)

        logger.info(f"Retrieved {len(results)} multimodal results")
        return sorted(results, key=lambda x: (x["relevance"], -x["score"]), reverse=True)

    def _load_image_data_store(self, db_path: str):
        """Load the image data store from disk."""
        image_store_file = os.path.join(db_path, "image_data.pkl")
        if os.path.exists(image_store_file):
            try:
                with open(image_store_file, 'rb') as f:
                    self._image_data_store = pickle.load(f)
                logger.info(f"Loaded {len(self._image_data_store)} images from store")
            except Exception as e:
                logger.warning(f"Failed to load image data store: {e}")
                self._image_data_store = {}
        else:
            self._image_data_store = {}

    def _reconstruct_images(self, image_refs: List[Dict]) -> List[Dict]:
        """Reconstruct images with base64 data and duplicate handling."""
        reconstructed_images = []

        for img_ref in image_refs:
            # Handle duplicate references
            if img_ref.get("type") == "duplicate_reference":
                original_id = img_ref.get("original_image_id")
                if original_id and hasattr(self, '_image_data_store') and original_id in self._image_data_store:
                    # Return original image data
                    original_data = img_ref.copy()
                    original_data["base64"] = self._image_data_store[original_id]
                    original_data["is_duplicate"] = True
                    reconstructed_images.append(original_data)
                else:
                    # Just add the reference without base64
                    reconstructed_images.append(img_ref)
                continue

            if img_ref.get("has_base64") and hasattr(self, '_image_data_store'):
                image_id = img_ref.get("image_id")
                if image_id in self._image_data_store:
                    # Add the base64 data back
                    full_image = img_ref.copy()
                    full_image["base64"] = self._image_data_store[image_id]
                    reconstructed_images.append(full_image)
                else:
                    # Image data not found, keep reference only
                    reconstructed_images.append(img_ref)
            else:
                # No base64 data expected
                reconstructed_images.append(img_ref)

        return reconstructed_images

    def _calculate_relevance(self, text: str, query: str, metadata: Dict) -> float:
        """Calculate relevance score."""
        # Base relevance
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        base_relevance = len(query_words & text_words) / len(query_words) if query_words else 0

        # Content type bonus
        if metadata.get("has_tables"):
            base_relevance += 0.1
        if metadata.get("has_images"):
            base_relevance += 0.1

        # Section relevance bonus
        section = metadata.get("section", "").lower()
        section_bonus = 0.1 if any(word in section for word in query_words) else 0.0

        return min(base_relevance + section_bonus, 1.0)

    def _save_metadata(self, db_path: str, pdf_files: List[UploadedFileMimic],
                       chunks: List[Dict], start_time: float):
        """Save vectorstore metadata and image data separately."""
        processing_time = time.time() - start_time

        # Count multimodal content
        total_tables = sum(len(c.get("tables", [])) for c in chunks)
        total_images = sum(len(c.get("images", [])) for c in chunks)

        # Save main metadata
        metadata = {
            "created": datetime.datetime.now().isoformat(),
            "processing_time": processing_time,
            "processed_files": [f.name for f in pdf_files],
            "total_chunks": len(chunks),
            "total_tables": total_tables,
            "total_images": total_images,
            "languages": list(set(c.get("metadata", {}).get("detected_language", "unknown")
                                  for c in chunks)),
            "multimodal_stats": {
                "chunks_with_tables": sum(1 for c in chunks if c.get("tables")),
                "chunks_with_images": sum(1 for c in chunks if c.get("images")),
                "chunks_with_both": sum(1 for c in chunks if c.get("tables") and c.get("images")),
            },
        }

        # Add image deduplication stats
        if hasattr(self.document_processor, 'seen_image_hashes'):
            unique_images = len(self.document_processor.seen_image_hashes)

            metadata["image_stats"] = {
                "total_image_references": total_images,
                "unique_images": unique_images,
                "deduplication_ratio": (total_images - unique_images) / max(total_images, 1) if total_images > 0 else 0
            }

            logger.info(f"Image deduplication: {total_images} references -> {unique_images} unique images")

        # Save metadata file
        with open(os.path.join(db_path, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)

        # Save image data store separately
        if hasattr(self, '_image_data_store') and self._image_data_store:
            image_store_file = os.path.join(db_path, "image_data.pkl")
            try:
                with open(image_store_file, 'wb') as f:
                    pickle.dump(self._image_data_store, f)
                logger.info(f"Saved {len(self._image_data_store)} images to external store")
            except Exception as e:
                logger.warning(f"Failed to save image data store: {e}")

    def _format_db_name(self, name: str) -> str:
        """Sanitize and format the database name."""
        name = name.lower().strip()
        name = re.sub(r'[^a-zA-Z0-9_]+', '_', name)
        name = re.sub(r'_{2,}', '_', name)
        return name.strip('_')

    def get_cache_info(self) -> Dict[str, Any]:
        """Get model cache information."""
        if self.model_cache:
            return self.model_cache.get_cache_info()
        return {"enabled": False}

    def clear_model_cache(self) -> bool:
        """Clear model cache."""
        if self.model_cache:
            return self.model_cache.clear_cache()
        return False

    def preload_models(self) -> None:
        """Preload all models to cache."""
        if self.model_cache:
            self.model_cache.preload_all_models(self.settings["embeddings_model_path"])

    def get_statistics(self, db_path: str = None) -> Dict:
        """Get comprehensive statistics including multimodal content."""
        stats = {
            "system": {
                "device": self.settings["device"],
                "multimodal_enabled": True,
                "extract_images": self.settings.get("extract_images", True),
                "include_tables": self.settings.get("include_tables", True)
            }
        }

        if db_path and os.path.exists(os.path.join(db_path, "metadata.json")):
            with open(os.path.join(db_path, "metadata.json"), 'r') as f:
                stats["database"] = json.load(f)

        return stats

    def list_databases(self) -> List[Dict[str, Any]]:
        """Return a list of available FAISS vectorstores with multimodal metadata."""
        databases = []

        try:
            if not os.path.exists(self.settings["database_directory"]):
                return databases

            for root, dirs, files in os.walk(self.settings["database_directory"]):
                if "index.faiss" in files:
                    db_path = root
                    rel_path = os.path.relpath(db_path, self.settings["database_directory"])
                    path_parts = rel_path.split(os.sep)

                    if len(path_parts) >= 2:
                        category = path_parts[0]
                        db_name = path_parts[1]
                    else:
                        category = "default"
                        db_name = path_parts[0] if path_parts else "unknown"

                    # Load metadata
                    metadata_file = os.path.join(db_path, "metadata.json")
                    metadata = {}
                    if os.path.exists(metadata_file):
                        try:
                            with open(metadata_file, 'r') as f:
                                metadata = json.load(f)
                        except Exception as e:
                            logger.warning(f"Failed to load metadata for {db_path}: {e}")

                    # Calculate database size
                    db_size_mb = 0
                    try:
                        for file in os.listdir(db_path):
                            file_path = os.path.join(db_path, file)
                            if os.path.isfile(file_path):
                                db_size_mb += os.path.getsize(file_path)
                        db_size_mb = db_size_mb / (1024 * 1024)
                    except:
                        db_size_mb = 0

                    # Create database info
                    multimodal_stats = metadata.get("multimodal_stats", {})
                    db_info = {
                        "name": db_name,
                        "category": category,
                        "path": db_path,
                        "processed_files": metadata.get("processed_files", []),
                        "total_chunks": metadata.get("total_chunks", 0),
                        "total_tables": metadata.get("total_tables", 0),
                        "total_images": metadata.get("total_images", 0),
                        "multimodal_stats": multimodal_stats,
                        "database_size_mb": db_size_mb,
                        "created_timestamp": metadata.get("created", "Unknown"),
                        "processing_time": metadata.get("processing_time", 0),
                        "languages": metadata.get("languages", []),
                    }

                    databases.append(db_info)

            databases.sort(key=lambda x: x.get("created_timestamp", ""), reverse=True)
            logger.info(f"Found {len(databases)} multimodal FAISS databases")
            return databases

        except Exception as e:
            logger.error(f"Error listing databases: {e}")
            return []

    def cleanup(self):
        """Clean up resources."""
        self._embeddings_model = None
        if hasattr(self, '_image_data_store'):
            self._image_data_store.clear()
        gc.collect()
        if cuda.is_available():
            cuda.empty_cache()
        logger.info("Cleanup completed")