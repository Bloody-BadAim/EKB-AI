#!/usr/bin/env python3
"""
Enhanced Caching System for PDF Processing and Database Creation
Implements persistent disk-based caching for all extraction steps.
"""

import os
import json
import pickle
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class CacheManager:
    """
    Comprehensive caching system for PDF processing pipeline.
    Caches: PDF extraction, embeddings, queries, and full databases.
    """

    def __init__(self, cache_directory: str = "cache", ttl_hours: int = 24):
        """
        Initialize cache manager.

        Args:
            cache_directory: Root directory for all cache files
            ttl_hours: Time-to-live for cache entries in hours
        """
        self.cache_dir = Path(cache_directory)
        self.ttl_hours = ttl_hours

        # Create cache subdirectories
        self.pdf_cache_dir = self.cache_dir / "pdf_extractions"
        self.embedding_cache_dir = self.cache_dir / "embeddings"
        self.query_cache_dir = self.cache_dir / "queries"
        self.database_cache_dir = self.cache_dir / "databases"

        # Create all directories
        for dir_path in [self.pdf_cache_dir, self.embedding_cache_dir,
                         self.query_cache_dir, self.database_cache_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Cache manager initialized: {self.cache_dir}")

    def _get_file_hash(self, file_content: bytes, filename: str) -> str:
        """Generate unique hash for file content + name."""
        hasher = hashlib.sha256()
        hasher.update(file_content)
        hasher.update(filename.encode('utf-8'))
        return hasher.hexdigest()

    def _get_text_hash(self, text: str) -> str:
        """Generate hash for text content."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def _is_cache_valid(self, cache_file: Path) -> bool:
        """Check if cache file is still valid (within TTL)."""
        if not cache_file.exists():
            return False

        # Check age
        file_age = time.time() - cache_file.stat().st_mtime
        max_age = self.ttl_hours * 3600  # Convert to seconds

        return file_age < max_age

    def _save_cache_entry(self, cache_file: Path, data: Any, metadata: Dict = None):
        """Save data to cache with metadata."""
        cache_entry = {
            "data": data,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat(),
            "ttl_hours": self.ttl_hours
        }

        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_entry, f)
            logger.debug(f"Saved cache: {cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save cache {cache_file}: {e}")

    def _load_cache_entry(self, cache_file: Path) -> Optional[Any]:
        """Load data from cache file."""
        if not self._is_cache_valid(cache_file):
            return None

        try:
            with open(cache_file, 'rb') as f:
                cache_entry = pickle.load(f)
            logger.debug(f"Cache hit: {cache_file}")
            return cache_entry["data"]
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_file}: {e}")
            return None

    # ==================== PDF EXTRACTION CACHING ====================

    def get_pdf_extraction_cache(self, file_content: bytes, filename: str,
                                 settings_hash: str) -> Optional[Dict]:
        """
        Get cached PDF extraction results.

        Args:
            file_content: Raw PDF bytes
            filename: PDF filename
            settings_hash: Hash of processing settings

        Returns:
            Cached extraction results or None
        """
        file_hash = self._get_file_hash(file_content, filename)
        cache_key = f"{file_hash}_{settings_hash}"
        cache_file = self.pdf_cache_dir / f"{cache_key}.pkl"

        return self._load_cache_entry(cache_file)

    def save_pdf_extraction_cache(self, file_content: bytes, filename: str,
                                  settings_hash: str, extraction_result: Dict):
        """
        Save PDF extraction results to cache.

        Args:
            file_content: Raw PDF bytes
            filename: PDF filename
            settings_hash: Hash of processing settings
            extraction_result: Complete extraction result
        """
        file_hash = self._get_file_hash(file_content, filename)
        cache_key = f"{file_hash}_{settings_hash}"
        cache_file = self.pdf_cache_dir / f"{cache_key}.pkl"

        metadata = {
            "filename": filename,
            "file_size": len(file_content),
            "settings_hash": settings_hash,
            "chunks_count": len(extraction_result.get("chunks", [])),
            "tables_count": len(extraction_result.get("tables", [])),
            "images_count": len(extraction_result.get("images", []))
        }

        self._save_cache_entry(cache_file, extraction_result, metadata)

    # ==================== EMBEDDINGS CACHING ====================

    def get_embeddings_cache(self, text_chunks: List[str], model_name: str) -> Optional[List]:
        """
        Get cached embeddings for text chunks.

        Args:
            text_chunks: List of text chunks to embed
            model_name: Embeddings model name

        Returns:
            List of embeddings or None
        """
        # Create hash from all chunks + model
        combined_text = "\n".join(text_chunks)
        text_hash = self._get_text_hash(combined_text + model_name)
        cache_file = self.embedding_cache_dir / f"{text_hash}.pkl"

        return self._load_cache_entry(cache_file)

    def save_embeddings_cache(self, text_chunks: List[str], model_name: str,
                              embeddings: List):
        """
        Save embeddings to cache.

        Args:
            text_chunks: Original text chunks
            model_name: Embeddings model name
            embeddings: Generated embeddings
        """
        combined_text = "\n".join(text_chunks)
        text_hash = self._get_text_hash(combined_text + model_name)
        cache_file = self.embedding_cache_dir / f"{text_hash}.pkl"

        metadata = {
            "model_name": model_name,
            "chunks_count": len(text_chunks),
            "embedding_dimension": len(embeddings[0]) if embeddings else 0
        }

        self._save_cache_entry(cache_file, embeddings, metadata)

    # ==================== QUERY RESULT CACHING ====================

    def get_query_cache(self, vectorstore_path: str, query: str,
                        top_k: int, filters: Dict = None) -> Optional[List]:
        """
        Get cached query results.

        Args:
            vectorstore_path: Path to vectorstore
            query: Search query
            top_k: Number of results
            filters: Additional filters

        Returns:
            Cached query results or None
        """
        # Create cache key from all parameters
        cache_data = {
            "vectorstore": vectorstore_path,
            "query": query.strip().lower(),
            "top_k": top_k,
            "filters": filters or {}
        }
        cache_hash = self._get_text_hash(json.dumps(cache_data, sort_keys=True))
        cache_file = self.query_cache_dir / f"{cache_hash}.pkl"

        return self._load_cache_entry(cache_file)

    def save_query_cache(self, vectorstore_path: str, query: str, top_k: int,
                         filters: Dict, results: List):
        """
        Save query results to cache.

        Args:
            vectorstore_path: Path to vectorstore
            query: Search query
            top_k: Number of results
            filters: Additional filters
            results: Query results
        """
        cache_data = {
            "vectorstore": vectorstore_path,
            "query": query.strip().lower(),
            "top_k": top_k,
            "filters": filters or {}
        }
        cache_hash = self._get_text_hash(json.dumps(cache_data, sort_keys=True))
        cache_file = self.query_cache_dir / f"{cache_hash}.pkl"

        metadata = {
            "query": query,
            "results_count": len(results),
            "vectorstore_path": vectorstore_path
        }

        self._save_cache_entry(cache_file, results, metadata)

    # ==================== DATABASE CACHING ====================

    def get_database_cache(self, file_list: List[Tuple[str, str]],
                           settings_hash: str) -> Optional[str]:
        """
        Get cached database path for identical file set + settings.

        Args:
            file_list: List of (filename, file_hash) tuples
            settings_hash: Hash of processing settings

        Returns:
            Path to cached database or None
        """
        # Sort file list for consistent hashing
        sorted_files = sorted(file_list)
        files_data = json.dumps(sorted_files) + settings_hash
        db_hash = self._get_text_hash(files_data)

        cache_file = self.database_cache_dir / f"{db_hash}.json"

        if self._is_cache_valid(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)

                db_path = cache_data.get("database_path")
                if db_path and os.path.exists(db_path):
                    logger.info(f"Database cache hit: {db_path}")
                    return db_path
            except Exception as e:
                logger.warning(f"Failed to load database cache: {e}")

        return None

    def save_database_cache(self, file_list: List[Tuple[str, str]],
                            settings_hash: str, database_path: str,
                            stats: Dict):
        """
        Save database cache reference.

        Args:
            file_list: List of (filename, file_hash) tuples
            settings_hash: Hash of processing settings
            database_path: Path to created database
            stats: Database creation statistics
        """
        sorted_files = sorted(file_list)
        files_data = json.dumps(sorted_files) + settings_hash
        db_hash = self._get_text_hash(files_data)

        cache_file = self.database_cache_dir / f"{db_hash}.json"

        cache_data = {
            "database_path": database_path,
            "file_list": sorted_files,
            "settings_hash": settings_hash,
            "stats": stats,
            "created": datetime.now().isoformat()
        }

        try:
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f, indent=2)
            logger.info(f"Saved database cache: {cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save database cache: {e}")

    # ==================== CACHE MANAGEMENT ====================

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics."""
        stats = {
            "cache_directory": str(self.cache_dir),
            "ttl_hours": self.ttl_hours,
            "directories": {}
        }

        # Count files in each cache directory
        for name, cache_dir in [
            ("pdf_extractions", self.pdf_cache_dir),
            ("embeddings", self.embedding_cache_dir),
            ("queries", self.query_cache_dir),
            ("databases", self.database_cache_dir)
        ]:
            if cache_dir.exists():
                files = list(cache_dir.glob("*"))
                valid_files = [f for f in files if self._is_cache_valid(f)]
                total_size = sum(f.stat().st_size for f in files if f.is_file())

                stats["directories"][name] = {
                    "total_files": len(files),
                    "valid_files": len(valid_files),
                    "expired_files": len(files) - len(valid_files),
                    "total_size_mb": total_size / (1024 * 1024),
                    "path": str(cache_dir)
                }

        return stats

    def cleanup_expired_cache(self) -> Dict[str, int]:
        """Remove expired cache files."""
        removed_counts = {
            "pdf_extractions": 0,
            "embeddings": 0,
            "queries": 0,
            "databases": 0
        }

        for name, cache_dir in [
            ("pdf_extractions", self.pdf_cache_dir),
            ("embeddings", self.embedding_cache_dir),
            ("queries", self.query_cache_dir),
            ("databases", self.database_cache_dir)
        ]:
            if cache_dir.exists():
                for cache_file in cache_dir.glob("*"):
                    if cache_file.is_file() and not self._is_cache_valid(cache_file):
                        try:
                            cache_file.unlink()
                            removed_counts[name] += 1
                        except Exception as e:
                            logger.warning(f"Failed to remove {cache_file}: {e}")

        logger.info(f"Cache cleanup completed: {removed_counts}")
        return removed_counts

    def clear_all_cache(self) -> bool:
        """Clear all cache files."""
        try:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)

            # Recreate directories
            for dir_path in [self.pdf_cache_dir, self.embedding_cache_dir,
                             self.query_cache_dir, self.database_cache_dir]:
                dir_path.mkdir(parents=True, exist_ok=True)

            logger.info("All cache cleared")
            return True
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")
            return False

    def get_settings_hash(self, settings: Dict) -> str:
        """Generate hash for settings dictionary."""
        # Only include settings that affect processing
        relevant_settings = {
            k: v for k, v in settings.items()
            if k in [
                'chunk_size', 'chunk_overlap', 'include_tables', 'include_images',
                'extract_images', 'ocr_strategy', 'quality_threshold',
                'clean_text', 'auto_detect_language', 'embeddings_model_path'
            ]
        }
        return self._get_text_hash(json.dumps(relevant_settings, sort_keys=True))