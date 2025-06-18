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
        try:
            self.settings = load_component_settings("VectorStoreManager", custom_settings)

            logger.info(f"VectorStoreManager initialized:")
            logger.info(f"  Device: {self.settings['device']}")
            logger.info(f"  Extract images: {self.settings.get('extract_images', True)}")
            logger.info(f"  Include tables: {self.settings.get('include_tables', True)}")

            # Initialize document processor
            self.document_processor = DocumentProcessor(self.settings)
            self._setup_directories()

            self._embeddings_model = None
        except Exception as e:
            logger.exception("Exception in VectorStoreManager.__init__")

    def _setup_directories(self):
        """Setup required directories."""
        try:
            dirs_to_create = [
                self.settings["database_directory"],
                self.settings.get("cache_directory", "cache"),
            ]

            for dir_path in dirs_to_create:
                if dir_path:
                    os.makedirs(dir_path, exist_ok=True)
        except Exception as e:
            logger.exception("Exception in _setup_directories")

    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        """Get cached embeddings model."""
        try:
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
        except Exception as e:
            logger.exception("Exception in get_embeddings_model")
            raise

    def create_vectorstore(self, name: str, pdf_files: List[UploadedFileMimic],
                           category: str = "default") -> str:
        """Create vectorstore with illegal document filtering."""
        try:
            start_time = time.time()

            from src.data_access.FileHandler import FileHandler
            file_handler = FileHandler()

            legal_files = file_handler.check_documents(pdf_files)

            if len(legal_files) != len(pdf_files):
                removed_count = len(pdf_files) - len(legal_files)
                logger.warning(f"⚠️ Removed {removed_count} potentially illegal files")
                illegal_files = [f for f in pdf_files if f not in legal_files]
                for illegal_file in illegal_files:
                    logger.warning(f"  - Removed: {illegal_file.name}")

            legal_files = [f for f in legal_files if f.name.lower().endswith('.pdf')]
            if not legal_files:
                raise ValueError("No legal PDF files to process")

            logger.info(f"Processing {len(legal_files)} legal PDF files")

            pdf_files = [f for f in legal_files if f.name.lower().endswith('.pdf')]
            if not pdf_files:
                raise ValueError("No PDF files provided")

            db_name = self._format_db_name(name)
            db_path = os.path.join(self.settings["database_directory"], category, db_name)
            os.makedirs(os.path.dirname(db_path), exist_ok=True)

            logger.info(f"Creating multimodal vectorstore: {name}")
            logger.info(f"  Processing {len(pdf_files)} PDF files")
            logger.info(f"  Database path: {db_path}")

            chunks = self._process_files_to_chunks(pdf_files)
            if not chunks:
                raise ValueError("No chunks generated")

            documents = self._create_documents(chunks)

            if os.path.exists(db_path):
                vectorstore = FAISS.load_local(db_path, self.get_embeddings_model(),
                                               allow_dangerous_deserialization=True)
                vectorstore.add_documents(documents)
                logger.info(f"Updated existing vectorstore with {len(documents)} new documents")
            else:
                vectorstore = FAISS.from_documents(documents, self.get_embeddings_model())
                logger.info(f"Created new vectorstore with {len(documents)} documents")

            vectorstore.save_local(db_path)

            self._save_metadata(db_path, pdf_files, chunks, start_time)

            processing_time = time.time() - start_time
            logger.info(f"Multimodal vectorstore created: {db_path}")
            logger.info(f"{len(chunks)} chunks processed in {processing_time:.2f}s")

            return db_path
        except Exception as e:
            logger.exception("Exception in create_vectorstore")
            raise

    def _process_files_to_chunks(self, pdf_files: List[UploadedFileMimic]) -> List[Dict]:
        """Process PDF files into multimodal chunks."""
        try:
            logger.info(f"Processing {len(pdf_files)} PDFs with multimodal extraction...")

            all_chunks = []
            failed_files = []
            max_workers = min(self.settings.get("max_workers", 4), len(pdf_files))

            def process_file(file: UploadedFileMimic) -> List[Dict[str, Any]]:
                try:
                    result = self.document_processor.process_pdf(file)

                    if not result.get("chunks"):
                        logger.warning(f"No chunks from {file.name}")
                        return []

                    processed_chunks = result["chunks"]

                    enriched_chunks = []
                    for chunk_idx, chunk in enumerate(processed_chunks):
                        text = chunk.get("text", "").strip()
                        tables = chunk.get("tables", [])
                        images = chunk.get("images", [])

                        if not text and not tables and not images:
                            continue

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

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(process_file, f) for f in pdf_files]
                for future in as_completed(futures):
                    try:
                        chunks = future.result()
                        all_chunks.extend(chunks)
                    except Exception as e:
                        logger.error(f"Exception in thread during file processing: {e}")

            if failed_files:
                logger.warning(f"Failed files: {', '.join(failed_files)}")

            total_tables = sum(len(c.get("tables", [])) for c in all_chunks)
            total_images = sum(len(c.get("images", [])) for c in all_chunks)
            chunks_with_tables = sum(1 for c in all_chunks if c.get("tables"))
            chunks_with_images = sum(1 for c in all_chunks if c.get("images"))

            logger.info(f"Multimodal extraction complete:")
            logger.info(f"  Total chunks: {len(all_chunks)}")
            logger.info(f"  Tables: {total_tables} (in {chunks_with_tables} chunks)")
            logger.info(f"  Images: {total_images} (in {chunks_with_images} chunks)")

            return all_chunks
        except Exception as e:
            logger.exception("Exception in _process_files_to_chunks")
            return []

    def _create_documents(self, chunks: List[Dict]) -> List[Document]:
        """Create FAISS documents with proper metadata serialization."""
        try:
            documents = []

            for chunk in chunks:
                metadata = chunk.get("metadata", {}).copy()
                metadata["tables"] = self._serialize_tables(chunk.get("tables", []))
                metadata["images"] = self._serialize_images(chunk.get("images", []))
                metadata = self._ensure_json_serializable(metadata)
                text_content = chunk.get("text", "")

                document = Document(
                    page_content=text_content,
                    metadata=metadata
                )
                documents.append(document)

            return documents
        except Exception as e:
            logger.exception("Exception in _create_documents")
            return []

    def _serialize_tables(self, tables: List[Any]) -> List[Dict]:
        """Serialize tables for FAISS storage."""
        try:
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
        except Exception as e:
            logger.warning(f"Exception in _serialize_tables: {e}")
            return []

    def _serialize_images(self, images: List[Any]) -> List[Dict]:
        """Serialize images with external storage references."""
        try:
            serialized_images = []

            for img_idx, image in enumerate(images):
                if isinstance(image, dict) and image.get("base64"):
                    image_id = f"img_{len(serialized_images)}"

                    serialized_image = {
                        "image_id": image_id,
                        "description": image.get("description", ""),
                        "page_number": image.get("page_number", "unknown"),
                        "type": "base64_ref",
                        "has_base64": True
                    }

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
        except Exception as e:
            logger.warning(f"Exception in _serialize_images: {e}")
            return []

    def _ensure_json_serializable(self, obj: Any) -> Any:
        """Ensure object is JSON serializable."""
        try:
            if isinstance(obj, dict):
                return {k: self._ensure_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [self._ensure_json_serializable(item) for item in obj]
            elif isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            else:
                return str(obj)
        except Exception as e:
            logger.warning(f"Exception in _ensure_json_serializable: {e}")
            return str(obj)

    def query_vectorstore(self, path: str, query: str, top_k: int = 5,
                          language_filter: str = None, auto_translate: bool = True) -> List[Dict]:
        """Query vectorstore and retrieve multimodal content."""
        try:
            logger.info(f"Querying vectorstore with multimodal retrieval...")

            vectorstore = FAISS.load_local(path, self.get_embeddings_model(),
                                           allow_dangerous_deserialization=True)

            docs_with_scores = vectorstore.similarity_search_with_score(query, k=top_k)

            self._load_image_data_store(path)

            if language_filter:
                docs_with_scores = [(doc, score) for doc, score in docs_with_scores
                                    if doc.metadata.get("detected_language") == language_filter]

            results = []
            for doc, score in docs_with_scores:
                metadata = doc.metadata
                tables = metadata.get("tables", [])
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
        except Exception as e:
            logger.exception("Exception in query_vectorstore")
            return []

    def _load_image_data_store(self, db_path: str):
        """Load the image data store from disk."""
        try:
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
        except Exception as e:
            logger.warning(f"Exception in _load_image_data_store: {e}")
            self._image_data_store = {}

    def _reconstruct_images(self, image_refs: List[Dict]) -> List[Dict]:
        """Reconstruct images with base64 data."""
        try:
            reconstructed_images = []

            for img_ref in image_refs:
                if img_ref.get("has_base64") and hasattr(self, '_image_data_store'):
                    image_id = img_ref.get("image_id")
                    if image_id in self._image_data_store:
                        full_image = img_ref.copy()
                        full_image["base64"] = self._image_data_store[image_id]
                        reconstructed_images.append(full_image)
                    else:
                        reconstructed_images.append(img_ref)
                else:
                    reconstructed_images.append(img_ref)

            return reconstructed_images
        except Exception as e:
            logger.warning(f"Exception in _reconstruct_images: {e}")
            return []

    def _calculate_relevance(self, text: str, query: str, metadata: Dict) -> float:
        """Calculate relevance score."""
        try:
            query_words = set(query.lower().split())
            text_words = set(text.lower().split())
            base_relevance = len(query_words & text_words) / len(query_words) if query_words else 0

            if metadata.get("has_tables"):
                base_relevance += 0.1
            if metadata.get("has_images"):
                base_relevance += 0.1

            section = metadata.get("section", "").lower()
            section_bonus = 0.1 if any(word in section for word in query_words) else 0.0

            return min(base_relevance + section_bonus, 1.0)
        except Exception as e:
            logger.warning(f"Exception in _calculate_relevance: {e}")
            return 0.0

    def _save_metadata(self, db_path: str, pdf_files: List[UploadedFileMimic],
                       chunks: List[Dict], start_time: float):
        """Save vectorstore metadata and image data separately."""
        try:
            processing_time = time.time() - start_time

            total_tables = sum(len(c.get("tables", [])) for c in chunks)
            total_images = sum(len(c.get("images", [])) for c in chunks)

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

            with open(os.path.join(db_path, "metadata.json"), 'w') as f:
                json.dump(metadata, f, indent=2)

            if hasattr(self, '_image_data_store') and self._image_data_store:
                image_store_file = os.path.join(db_path, "image_data.pkl")
                try:
                    with open(image_store_file, 'wb') as f:
                        pickle.dump(self._image_data_store, f)
                    logger.info(f"Saved {len(self._image_data_store)} images to external store")
                except Exception as e:
                    logger.warning(f"Failed to save image data store: {e}")
        except Exception as e:
            logger.warning(f"Exception in _save_metadata: {e}")

    def _format_db_name(self, name: str) -> str:
        """Sanitize and format the database name."""
        try:
            name = name.lower().strip()
            name = re.sub(r'[^a-zA-Z0-9_]+', '_', name)
            name = re.sub(r'_{2,}', '_', name)
            return name.strip('_')
        except Exception as e:
            logger.warning(f"Exception in _format_db_name: {e}")
            return "default_db"

    def get_statistics(self, db_path: str = None) -> Dict:
        """Get comprehensive statistics including multimodal content."""
        try:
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
        except Exception as e:
            logger.warning(f"Exception in get_statistics: {e}")
            return {}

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

                    metadata_file = os.path.join(db_path, "metadata.json")
                    metadata = {}
                    if os.path.exists(metadata_file):
                        try:
                            with open(metadata_file, 'r') as f:
                                metadata = json.load(f)
                        except Exception as e:
                            logger.warning(f"Failed to load metadata for {db_path}: {e}")

                    db_size_mb = 0
                    try:
                        for file in os.listdir(db_path):
                            file_path = os.path.join(db_path, file)
                            if os.path.isfile(file_path):
                                db_size_mb += os.path.getsize(file_path)
                        db_size_mb = db_size_mb / (1024 * 1024)
                    except Exception as e:
                        logger.warning(f"Exception calculating db size: {e}")
                        db_size_mb = 0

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
        try:
            self._embeddings_model = None
            if hasattr(self, '_image_data_store'):
                self._image_data_store.clear()
            gc.collect()
            if cuda.is_available():
                cuda.empty_cache()
            logger.info("Cleanup completed")
        except Exception as e:
            logger.warning(f"Exception in cleanup: {e}")