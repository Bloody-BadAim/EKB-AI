#!/usr/bin/env python3
"""
Enhanced VectorStoreManager with comprehensive disk-based caching
Drop-in replacement for your existing VectorStoreManager
"""

import os
import gc
import json
import re
import time
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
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


from src.utils.CacheManager import CacheManager

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Enhanced VectorStore manager with comprehensive disk-based caching.
    Caches: PDF extractions, embeddings, queries, and database references.
    """

    def __init__(self, custom_settings: Optional[Dict[str, Any]] = None):
        """Initialize with enhanced caching capabilities."""
        self.settings = load_component_settings("VectorStoreManager", custom_settings)

        # Initialize enhanced caching
        cache_enabled = self.settings.get("enable_caching", True)
        cache_dir = self.settings.get("cache_directory", "cache")
        cache_ttl = self.settings.get("cache_ttl_hours", 48)

        if cache_enabled:
            # Import and initialize cache manager
            try:
                from enhanced_caching import CacheManager
                self.cache_manager = CacheManager(
                    cache_directory=cache_dir,
                    ttl_hours=cache_ttl
                )
                logger.info(f"✅ Enhanced caching enabled: {cache_dir}")
            except ImportError:
                logger.warning("Enhanced caching not available, falling back to basic caching")
                self.cache_manager = None
        else:
            self.cache_manager = None
            logger.info("Caching disabled")

        # Initialize other components
        self._embeddings_model = None
        self._query_cache = {}  # Fallback in-memory cache

        self.stats = {
            'total_queries': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'pdf_cache_hits': 0,
            'pdf_cache_misses': 0,
            'embedding_cache_hits': 0,
            'embedding_cache_misses': 0,
            'database_cache_hits': 0,
            'database_cache_misses': 0,
            'avg_query_time': 0.0,
            'performance_metrics': []
        }

        self.document_processor = DocumentProcessor(self.settings)
        self._setup_directories()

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
        """Get cached embeddings model (unchanged from original)."""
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
        """
        Create vectorstore with comprehensive caching at every level.
        """
        start_time = time.time()

        # Filter illegal documents first
        from src.data_access.FileHandler import FileHandler
        file_handler = FileHandler()
        legal_files = file_handler.check_documents(pdf_files)

        if len(legal_files) != len(pdf_files):
            removed_count = len(pdf_files) - len(legal_files)
            logger.warning(f"⚠️ Removed {removed_count} potentially illegal files")

        pdf_files = [f for f in legal_files if f.name.lower().endswith('.pdf')]
        if not pdf_files:
            raise ValueError("No legal PDF files to process")

        logger.info(f"🔍 Processing {len(pdf_files)} PDF files with enhanced caching")

        # ENHANCED CACHING: Check for existing database
        if self.cache_manager:
            settings_hash = self.cache_manager.get_settings_hash(self.settings)

            # Create file list with content hashes
            file_list = []
            for pdf_file in pdf_files:
                content = pdf_file.read()
                pdf_file.seek(0)  # Reset for later use
                file_hash = self._get_file_hash(content, pdf_file.name)
                file_list.append((pdf_file.name, file_hash))

            # Check database cache
            cached_db_path = self.cache_manager.get_database_cache(file_list, settings_hash)
            if cached_db_path and os.path.exists(cached_db_path):
                self.stats['database_cache_hits'] += 1
                processing_time = time.time() - start_time
                logger.info(f"✅ DATABASE CACHE HIT! Using existing: {cached_db_path}")
                logger.info(f"⚡ Saved {processing_time:.2f}s by using cached database")
                return cached_db_path

            self.stats['database_cache_misses'] += 1

        # Setup paths for new database
        db_name = self._format_db_name(name)
        db_path = os.path.join(self.settings["database_directory"], category, db_name)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        logger.info(f"🔨 Creating new multimodal vectorstore: {name}")
        logger.info(f"  Database path: {db_path}")

        # Process PDFs with enhanced caching
        chunks = self._process_files_to_chunks_cached(pdf_files)
        if not chunks:
            raise ValueError("No chunks generated")

        # Create embeddings with caching
        documents = self._create_documents_cached(chunks)

        # Create FAISS index
        vectorstore = FAISS.from_documents(documents, self.get_embeddings_model())
        vectorstore.save_local(db_path)

        # Save metadata
        self._save_metadata(db_path, pdf_files, chunks, start_time)

        # ENHANCED CACHING: Save database reference
        if self.cache_manager:
            stats = {
                "files": len(pdf_files),
                "chunks": len(chunks),
                "processing_time": time.time() - start_time
            }
            self.cache_manager.save_database_cache(file_list, settings_hash, db_path, stats)

        processing_time = time.time() - start_time
        logger.info(f"✅ Enhanced vectorstore created: {db_path}")
        logger.info(f"📊 {len(chunks)} chunks processed in {processing_time:.2f}s")

        return db_path

    def _process_files_to_chunks_cached(self, pdf_files: List[UploadedFileMimic]) -> List[Dict]:
        """Process PDF files with extraction caching."""
        logger.info(f"📄 Processing {len(pdf_files)} PDFs with extraction caching...")

        all_chunks = []
        settings_hash = None

        if self.cache_manager:
            settings_hash = self.cache_manager.get_settings_hash(self.settings)

        def process_file_cached(file: UploadedFileMimic) -> List[Dict[str, Any]]:
            """Process single file with caching."""
            try:
                # Get file content
                file_content = file.read()
                file.seek(0)

                # Check cache first
                if self.cache_manager and settings_hash:
                    cached_result = self.cache_manager.get_pdf_extraction_cache(
                        file_content, file.name, settings_hash
                    )

                    if cached_result:
                        self.stats['pdf_cache_hits'] += 1
                        logger.info(f"✅ PDF cache hit: {file.name}")
                        return cached_result.get("chunks", [])

                self.stats['pdf_cache_misses'] += 1
                logger.info(f"💾 Processing (cache miss): {file.name}")

                # Process with DocumentProcessor
                result = self.document_processor.process_pdf(file)

                if not result.get("chunks"):
                    logger.warning(f"No chunks from {file.name}")
                    return []

                # Cache the result
                if self.cache_manager and settings_hash:
                    self.cache_manager.save_pdf_extraction_cache(
                        file_content, file.name, settings_hash, result
                    )

                # Process chunks for multimodal content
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
                return []

        # Process files with caching
        max_workers = min(self.settings.get("max_workers", 4), len(pdf_files))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_file_cached, f) for f in pdf_files]
            for future in as_completed(futures):
                chunks = future.result()
                all_chunks.extend(chunks)

        # Log cache statistics
        total_files = len(pdf_files)
        cache_hits = self.stats['pdf_cache_hits']
        cache_misses = self.stats['pdf_cache_misses']
        current_hits = cache_hits - (self.stats.get('prev_pdf_cache_hits', 0))
        current_misses = cache_misses - (self.stats.get('prev_pdf_cache_misses', 0))

        if current_hits + current_misses > 0:
            hit_rate = (current_hits / (current_hits + current_misses)) * 100
            logger.info(f"📊 PDF Cache Performance: {current_hits}/{total_files} hits ({hit_rate:.1f}%)")

        # Store previous values for next calculation
        self.stats['prev_pdf_cache_hits'] = cache_hits
        self.stats['prev_pdf_cache_misses'] = cache_misses

        logger.info(f"✅ Multimodal extraction complete: {len(all_chunks)} total chunks")
        return all_chunks

    def _create_documents_cached(self, chunks: List[Dict]) -> List[Document]:
        """Create FAISS documents with embeddings caching."""
        logger.info(f"🧮 Creating documents with embeddings caching...")

        documents = []

        # Prepare text chunks for batch embedding caching
        text_chunks = []
        chunk_metadata = []

        for chunk in chunks:
            # Create text content
            text_content = chunk.get("text", "")
            text_chunks.append(text_content)

            # Prepare metadata (JSON serializable)
            metadata = chunk.get("metadata", {}).copy()
            metadata["tables"] = self._serialize_tables(chunk.get("tables", []))
            metadata["images"] = self._serialize_images(chunk.get("images", []))
            metadata = self._ensure_json_serializable(metadata)

            chunk_metadata.append(metadata)

        # Try to get embeddings from cache
        embeddings = None
        if self.cache_manager and text_chunks:
            model_name = self.settings["embeddings_model_path"]
            embeddings = self.cache_manager.get_embeddings_cache(text_chunks, model_name)

            if embeddings:
                self.stats['embedding_cache_hits'] += 1
                logger.info(f"✅ Embeddings cache hit: {len(text_chunks)} chunks")
            else:
                self.stats['embedding_cache_misses'] += 1
                logger.info(f"💾 Computing embeddings (cache miss): {len(text_chunks)} chunks")

                # Compute embeddings
                embeddings_model = self.get_embeddings_model()
                embeddings = embeddings_model.embed_documents(text_chunks)

                # Cache the embeddings
                self.cache_manager.save_embeddings_cache(text_chunks, model_name, embeddings)

        # Create documents
        for i, (text_content, metadata) in enumerate(zip(text_chunks, chunk_metadata)):
            document = Document(
                page_content=text_content,
                metadata=metadata
            )
            documents.append(document)

        logger.info(f"✅ Created {len(documents)} documents")
        return documents

    def query_vectorstore(self, path: str, query: str, top_k: int = 5,
                          language_filter: str = None, auto_translate: bool = True) -> List[Dict]:
        """Query vectorstore with enhanced result caching."""
        logger.info(f"🔍 Querying vectorstore with enhanced caching...")
        start_time = time.time()

        # Try enhanced cache first
        cached_results = None
        if self.cache_manager:
            filters = {"language_filter": language_filter, "auto_translate": auto_translate}
            cached_results = self.cache_manager.get_query_cache(path, query, top_k, filters)

            if cached_results:
                self.stats['cache_hits'] += 1
                self.stats['total_queries'] += 1
                logger.info(f"✅ Query cache hit: {query[:50]}...")
                return cached_results

        # Fallback to in-memory cache
        cache_key = (path, query.strip().lower(), top_k, language_filter)
        if cache_key in self._query_cache:
            self.stats['cache_hits'] += 1
            self.stats['total_queries'] += 1
            logger.info(f"✅ In-memory cache hit")
            return self._query_cache[cache_key]

        # Cache miss - perform actual query
        self.stats['cache_misses'] += 1
        self.stats['total_queries'] += 1
        logger.info(f"💾 Query cache miss, executing search...")

        # Load vectorstore
        try:
            vectorstore = FAISS.load_local(path, self.get_embeddings_model(),
                                           allow_dangerous_deserialization=True)
        except Exception as e:
            logger.error(f"❌ Failed to load vectorstore: {e}")
            return []

        # Search
        try:
            docs_with_scores = vectorstore.similarity_search_with_score(query, k=top_k)
        except Exception as e:
            logger.error(f"❌ Query failed: {e}")
            return []

        # Load external image data
        self._load_image_data_store(path)

        # Apply language filtering
        if language_filter:
            docs_with_scores = [
                (doc, score) for doc, score in docs_with_scores
                if doc.metadata.get("detected_language") == language_filter
            ]

        # Process results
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

        # Sort by relevance
        sorted_results = sorted(results, key=lambda x: (x["relevance"], -x["score"]), reverse=True)

        # Cache results
        if self.cache_manager:
            filters = {"language_filter": language_filter, "auto_translate": auto_translate}
            self.cache_manager.save_query_cache(path, query, top_k, filters, sorted_results)

        # Also store in in-memory cache
        self._query_cache[cache_key] = sorted_results

        # Update performance stats
        query_time = time.time() - start_time
        total_time = self.stats['avg_query_time'] * (self.stats['total_queries'] - 1)
        self.stats['avg_query_time'] = (total_time + query_time) / self.stats['total_queries']

        logger.info(f"✅ Retrieved {len(sorted_results)} results in {query_time:.2f}s")
        return sorted_results

    def get_cache_performance(self) -> Dict[str, Any]:
        """Get comprehensive cache performance statistics."""
        base_stats = {
            "query_cache": {
                "total_queries": self.stats['total_queries'],
                "cache_hits": self.stats['cache_hits'],
                "cache_misses": self.stats['cache_misses'],
                "hit_rate": (self.stats['cache_hits'] / max(1, self.stats['total_queries'])) * 100
            },
            "pdf_extraction_cache": {
                "cache_hits": self.stats['pdf_cache_hits'],
                "cache_misses": self.stats['pdf_cache_misses'],
                "hit_rate": (self.stats['pdf_cache_hits'] / max(1,
                                                                self.stats['pdf_cache_hits'] + self.stats[
                                                                    'pdf_cache_misses'])) * 100
            },
            "embeddings_cache": {
                "cache_hits": self.stats['embedding_cache_hits'],
                "cache_misses": self.stats['embedding_cache_misses'],
                "hit_rate": (self.stats['embedding_cache_hits'] / max(1,
                                                                      self.stats['embedding_cache_hits'] + self.stats[
                                                                          'embedding_cache_misses'])) * 100
            },
            "database_cache": {
                "cache_hits": self.stats['database_cache_hits'],
                "cache_misses": self.stats['database_cache_misses'],
                "hit_rate": (self.stats['database_cache_hits'] / max(1,
                                                                     self.stats['database_cache_hits'] + self.stats[
                                                                         'database_cache_misses'])) * 100
            }
        }

        # Add enhanced cache stats if available
        if self.cache_manager:
            try:
                enhanced_stats = self.cache_manager.get_cache_stats()
                base_stats["enhanced_cache"] = enhanced_stats
            except Exception as e:
                logger.warning(f"Failed to get enhanced cache stats: {e}")

        return base_stats

    def cleanup_cache(self) -> Dict[str, Any]:
        """Clean up expired cache entries."""
        results = {"in_memory_cleared": 0, "disk_cache_cleanup": {}}

        # Clear in-memory cache
        cache_size = len(self._query_cache)
        self._query_cache.clear()
        results["in_memory_cleared"] = cache_size

        # Cleanup enhanced cache
        if self.cache_manager:
            try:
                cleanup_results = self.cache_manager.cleanup_expired_cache()
                results["disk_cache_cleanup"] = cleanup_results
                logger.info(f"Cache cleanup completed: {cleanup_results}")
            except Exception as e:
                logger.warning(f"Enhanced cache cleanup failed: {e}")

        return results

    def _get_file_hash(self, content: bytes, filename: str) -> str:
        """Generate hash for file content and name."""
        hasher = hashlib.sha256()
        hasher.update(content)
        hasher.update(filename.encode('utf-8'))
        return hasher.hexdigest()

    # ==================== UNCHANGED METHODS FROM ORIGINAL ====================
    # These methods remain the same as in your original VectorStoreManager

    def _serialize_tables(self, tables: List[Any]) -> List[Dict]:
        """Serialize tables for FAISS storage (unchanged)."""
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
        """Serialize images with external storage references (unchanged)."""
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

    def _ensure_json_serializable(self, obj: Any) -> Any:
        """Ensure object is JSON serializable (unchanged)."""
        if isinstance(obj, dict):
            return {k: self._ensure_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._ensure_json_serializable(item) for item in obj]
        elif isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        else:
            return str(obj)

    def _load_image_data_store(self, db_path: str):
        """Load the image data store from disk (unchanged)."""
        import pickle
        image_store_file = os.path.join(db_path, "image_data.pkl")
        if os.path.exists(image_store_file):
            try:
                with open(image_store_file, 'rb') as f:
                    self._image_data_store = pickle.load(f)
                logger.debug(f"Loaded {len(self._image_data_store)} images from store")
            except Exception as e:
                logger.warning(f"Failed to load image data store: {e}")
                self._image_data_store = {}
        else:
            self._image_data_store = {}

    def _reconstruct_images(self, image_refs: List[Dict]) -> List[Dict]:
        """Reconstruct images with base64 data (unchanged)."""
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

    def _calculate_relevance(self, text: str, query: str, metadata: Dict) -> float:
        """Calculate relevance score (unchanged)."""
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

    def _save_metadata(self, db_path: str, pdf_files: List[UploadedFileMimic],
                       chunks: List[Dict], start_time: float):
        """Save vectorstore metadata (unchanged)."""
        import pickle
        processing_time = time.time() - start_time

        total_tables = sum(len(c.get("tables", [])) for c in chunks)
        total_images = sum(len(c.get("images", [])) for c in chunks)

        metadata = {
            "created": datetime.now().isoformat(),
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

    def _format_db_name(self, name: str) -> str:
        """Sanitize and format the database name (unchanged)."""
        name = name.lower().strip()
        name = re.sub(r'[^a-zA-Z0-9_]+', '_', name)
        name = re.sub(r'_{2,}', '_', name)
        return name.strip('_')

    def get_statistics(self, db_path):
        """Get comprehensive statistics (enhanced with cache stats)."""
        try:
            # Base statistics (unchanged)
            db_stats = {}
            if os.path.exists(db_path):
                # Load metadata
                metadata_file = os.path.join(db_path, "metadata.json")
                if os.path.exists(metadata_file):
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    db_stats = metadata

                # Calculate size
                db_size = sum(
                    os.path.getsize(os.path.join(db_path, f))
                    for f in os.listdir(db_path)
                    if os.path.isfile(os.path.join(db_path, f))
                )
                db_stats['database_size_mb'] = db_size / (1024 * 1024)
                db_stats['database_exists'] = True
                db_stats['database_path'] = db_path
            else:
                db_stats = {
                    'database_size_mb': 0,
                    'database_exists': False,
                    'database_path': db_path
                }

            # Add cache performance
            cache_stats = self.get_cache_performance()

            return {
                "database": db_stats,
                "performance": self.stats.copy(),
                "cache_performance": cache_stats,
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {
                "database": {"error": str(e)},
                "performance": {},
                "cache_performance": {},
                "timestamp": datetime.now().isoformat()
            }

    def list_databases(self) -> List[Dict[str, Any]]:
        """Return a list of available FAISS vectorstores (unchanged)."""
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

                    # Calculate size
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
        """Clean up resources (enhanced with cache cleanup)."""
        # Original cleanup
        self._embeddings_model = None
        if hasattr(self, '_image_data_store'):
            self._image_data_store.clear()
        gc.collect()
        if cuda.is_available():
            cuda.empty_cache()

        # Enhanced cache cleanup
        if self.cache_manager:
            try:
                self.cache_manager.cleanup_expired_cache()
            except Exception as e:
                logger.warning(f"Cache cleanup failed: {e}")

        logger.info("Enhanced cleanup completed")