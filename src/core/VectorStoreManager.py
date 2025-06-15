#!/usr/bin/env python3
"""
Updated VectorStoreManager with SettingsManager integration
Now loads from settings.json with intelligent defaults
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
from typing import List, Dict, Any, Optional, Set
import logging
import numpy as np
from tqdm import tqdm

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch import cuda
import torch
from sklearn.metrics.pairwise import cosine_similarity

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.utils.SettingsManager import get_settings, load_component_settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """High-performance VectorStore manager with settings.json integration."""

    def __init__(self, custom_settings: Optional[Dict[str, Any]] = None):
        """
        Initialize VectorStoreManager with settings from settings.json + custom overrides.

        Args:
            custom_settings: Optional custom settings to override defaults/JSON settings
        """
        # Load settings using the settings manager
        self.settings = load_component_settings("VectorStoreManager", custom_settings)

        logger.info(f"VectorStoreManager initialized:")
        logger.info(f"  Device: {self.settings['device']}")
        logger.info(f"  Batch size: {self.settings['batch_size']}")
        logger.info(f"  Workers: {self.settings['max_workers']}")
        logger.info(f"  Caching: {self.settings['enable_caching']}")
        logger.info(f"  Image extraction: {self.settings['extract_images']}")

        # Initialize document processor with same settings
        self.document_processor = DocumentProcessor(self.settings)
        self._setup_directories()

        # Performance tracking and caching
        self._embeddings_model = None
        self._embedding_cache = {}
        self.stats = {"cache_hits": 0, "cache_misses": 0, "processing_time": 0}

    def _setup_directories(self):
        """Setup required directories from settings."""
        dirs_to_create = [
            self.settings["database_directory"],
            self.settings["cache_directory"]
        ]

        for dir_path in dirs_to_create:
            if dir_path:  # Only create if path is specified
                os.makedirs(dir_path, exist_ok=True)
                logger.debug(f"Ensured directory exists: {dir_path}")

    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        """Get cached embeddings model with settings-based configuration."""
        if self._embeddings_model is None:
            model_kwargs = {"device": self.settings["device"]}

            # GPU optimizations if CUDA available and enabled
            if self.settings["device"] == "cuda" and cuda.is_available():
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                except:
                    pass

            # Encode kwargs from settings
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
                logger.info(
                    f"✓ Embeddings model loaded: {self.settings['embeddings_model_path']} on {self.settings['device']}")
            except Exception as e:
                logger.warning(f"Initial model loading failed: {e}")
                logger.info("Trying with minimal configuration...")

                # Fallback configuration
                self._embeddings_model = HuggingFaceEmbeddings(
                    model_name=self.settings["embeddings_model_path"],
                    model_kwargs={"device": self.settings["device"]},
                    encode_kwargs={"batch_size": 16}
                )
                logger.info(f"✓ Embeddings model loaded with minimal config on {self.settings['device']}")

        return self._embeddings_model

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _cache_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings with intelligent caching based on settings."""
        if not self.settings["enable_caching"]:
            return self.get_embeddings_model().embed_documents(texts)

        # Check cache for all texts
        cached_embeddings = {}
        texts_to_embed = []

        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)

            # Check memory cache
            if cache_key in self._embedding_cache:
                cached_embeddings[i] = self._embedding_cache[cache_key]
                self.stats["cache_hits"] += 1
            else:
                # Check disk cache if enabled
                if self.settings.get("cache_embeddings_to_disk", False):
                    cache_file = os.path.join(self.settings["cache_directory"], f"{cache_key}.pkl")
                    if os.path.exists(cache_file):
                        try:
                            with open(cache_file, 'rb') as f:
                                embedding = pickle.load(f)
                                cached_embeddings[i] = embedding
                                self._embedding_cache[cache_key] = embedding
                                self.stats["cache_hits"] += 1
                                continue
                        except:
                            pass

                texts_to_embed.append((i, text, cache_key))
                self.stats["cache_misses"] += 1

        # Embed non-cached texts
        if texts_to_embed:
            batch_texts = [text for _, text, _ in texts_to_embed]

            try:
                batch_embeddings = self.get_embeddings_model().embed_documents(batch_texts)
            except Exception as e:
                logger.error(f"Embedding failed: {e}")
                # Fallback to individual embeddings
                batch_embeddings = []
                for text in batch_texts:
                    try:
                        emb = self.get_embeddings_model().embed_documents([text])
                        batch_embeddings.extend(emb)
                    except Exception as e2:
                        logger.error(f"Single text embedding failed: {e2}")
                        # Use zero vector as fallback
                        batch_embeddings.append([0.0] * 384)

            # Cache new embeddings
            for j, (i, text, cache_key) in enumerate(texts_to_embed):
                if j < len(batch_embeddings):
                    embedding = np.array(batch_embeddings[j])
                    cached_embeddings[i] = embedding

                    # Memory cache
                    self._embedding_cache[cache_key] = embedding

                    # Disk cache if enabled
                    if self.settings.get("cache_embeddings_to_disk", False):
                        cache_file = os.path.join(self.settings["cache_directory"], f"{cache_key}.pkl")
                        try:
                            with open(cache_file, 'wb') as f:
                                pickle.dump(embedding, f)
                        except:
                            pass

        return np.array([cached_embeddings[i] for i in range(len(texts))])

    def _deduplicate_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Remove duplicates using settings-based configuration."""
        if not self.settings["enable_deduplication"] or len(chunks) < 2:
            return chunks

        # Step 1: Remove exact duplicates
        seen_hashes = set()
        unique_chunks = []
        for chunk in chunks:
            text_hash = hashlib.md5(chunk["text"].encode()).hexdigest()
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique_chunks.append(chunk)

        # Step 2: Semantic deduplication
        similarity_threshold = self.settings.get("similarity_threshold_dedup", 0.95)

        if len(unique_chunks) > 500:
            texts = [chunk["text"] for chunk in unique_chunks]
            embeddings = self._cache_embeddings(texts)
            similarity_matrix = cosine_similarity(embeddings)

            to_remove = set()
            for i in range(len(unique_chunks)):
                if i in to_remove:
                    continue
                for j in range(i + 1, len(unique_chunks)):
                    if j in to_remove:
                        continue
                    if similarity_matrix[i][j] > similarity_threshold:
                        # Keep longer chunk
                        if len(unique_chunks[i]["text"]) >= len(unique_chunks[j]["text"]):
                            to_remove.add(j)
                        else:
                            to_remove.add(i)
                            break

            unique_chunks = [chunk for i, chunk in enumerate(unique_chunks) if i not in to_remove]

        logger.info(f"Deduplication: {len(chunks)} → {len(unique_chunks)} chunks")
        return unique_chunks

    def create_vectorstore(self, name: str, pdf_files: List[UploadedFileMimic],
                           category: str = "default") -> str:
        """Create or update vectorstore using settings configuration."""
        start_time = time.time()

        # Validate PDFs only
        pdf_files = [f for f in pdf_files if f.name.lower().endswith('.pdf')]
        if not pdf_files:
            raise ValueError("No PDF files provided")

        # Setup paths using settings
        db_name = self._format_db_name(name)
        db_path = os.path.join(self.settings["database_directory"], category, db_name)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        logger.info(f"Creating vectorstore: {name} ({len(pdf_files)} PDFs)")

        # Check for incremental update if enabled
        if self.settings.get("incremental_indexing", True) and os.path.exists(db_path):
            existing_files = self._get_processed_files(db_path)
            new_files = [f for f in pdf_files if f.name not in existing_files]
            if not new_files:
                logger.info("All files already processed")
                return db_path
            pdf_files = new_files
            logger.info(f"Incremental update: {len(new_files)} new files")

        # Process PDFs to chunks
        chunks = self._process_files_to_chunks(pdf_files)
        if not chunks:
            raise ValueError("No chunks generated")

        # Create or update vectorstore
        documents = [Document(page_content=chunk["text"], metadata=chunk["metadata"])
                     for chunk in chunks]

        if os.path.exists(db_path):
            # Update existing
            vectorstore = FAISS.load_local(db_path, self.get_embeddings_model(),
                                           allow_dangerous_deserialization=True)
            vectorstore.add_documents(documents)
        else:
            # Create new
            vectorstore = FAISS.from_documents(documents, self.get_embeddings_model())

        # Save vectorstore and metadata
        vectorstore.save_local(db_path)
        self._save_metadata(db_path, pdf_files, chunks, start_time)

        processing_time = time.time() - start_time
        self.stats["processing_time"] += processing_time

        # Calculate cache hit rate
        total_cache_operations = self.stats["cache_hits"] + self.stats["cache_misses"]
        cache_hit_rate = (
                    self.stats["cache_hits"] / total_cache_operations * 100) if total_cache_operations > 0 else 0.0

        logger.info(f"✅ Vectorstore created: {db_path}")
        logger.info(f"📊 {len(chunks)} chunks, {processing_time:.2f}s")
        logger.info(f"💾 Cache hit rate: {cache_hit_rate:.1f}%")

        return db_path

    def _process_files_to_chunks(self, pdf_files: List[UploadedFileMimic]) -> List[Dict]:
        """Process PDFs to quality chunks using settings configuration."""
        logger.info(f"Processing {len(pdf_files)} PDF files...")

        # Use settings for worker count
        max_workers = min(self.settings["max_workers"], len(pdf_files))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {executor.submit(self.document_processor.process_pdf, pdf): pdf
                              for pdf in pdf_files}

            processed_results = []
            failed_files = []

            timeout = self.settings.get("timeout_seconds", 300)

            for future in as_completed(future_to_file, timeout=timeout):
                pdf_file = future_to_file[future]
                try:
                    result = future.result(timeout=timeout)
                    min_length = self.settings.get("min_content_length", 50)

                    if result and result.get("text") and len(result["text"].strip()) > min_length:
                        processed_results.append(result)
                        logger.info(f"✓ Successfully processed: {pdf_file.name}")
                    else:
                        failed_files.append(pdf_file.name)
                        logger.warning(f"⚠ Minimal content from: {pdf_file.name}")
                except Exception as e:
                    failed_files.append(pdf_file.name)
                    logger.error(f"❌ Failed to process {pdf_file.name}: {e}")

        if failed_files:
            logger.warning(f"Failed to process {len(failed_files)} files: {', '.join(failed_files[:3])}" +
                           (f" and {len(failed_files) - 3} more" if len(failed_files) > 3 else ""))

        if not processed_results:
            raise ValueError("No PDF files could be processed successfully. Check file formats and try again.")

        # Convert to chunks
        all_chunks = []
        for result in processed_results:
            text = result.get("text", "")
            metadata = result.get("metadata", {})

            if not text or len(text.strip()) < self.settings.get("min_content_length", 100):
                continue

            # Create chunks using existing method or manual chunking
            try:
                if hasattr(self.document_processor, 'prepare_documents_for_embedding'):
                    chunks = self.document_processor.prepare_documents_for_embedding([result])
                elif hasattr(self.document_processor, 'create_chunks_from_text'):
                    chunks = self.document_processor.create_chunks_from_text(text, metadata)
                else:
                    # Manual chunking fallback
                    from langchain_text_splitters import RecursiveCharacterTextSplitter
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=self.settings.get("chunk_size", 1024),
                        chunk_overlap=self.settings.get("chunk_overlap", 200)
                    )
                    chunk_texts = text_splitter.split_text(text)
                    chunks = []
                    for i, chunk_text in enumerate(chunk_texts):
                        if len(chunk_text.strip()) < 50:
                            continue
                        chunk_metadata = metadata.copy()
                        chunk_metadata.update({
                            "chunk_id": i,
                            "chunk_count": len(chunk_texts),
                            "chunk_length": len(chunk_text),
                        })
                        chunks.append({
                            "text": chunk_text,
                            "metadata": chunk_metadata
                        })

                # Filter by quality using settings threshold
                quality_threshold = self.settings.get("quality_threshold", 0.7)
                quality_chunks = [c for c in chunks
                                  if self._calculate_chunk_quality(c["text"]) >= quality_threshold]
                all_chunks.extend(quality_chunks)

            except Exception as e:
                logger.error(f"Error creating chunks for {metadata.get('filename', 'unknown')}: {e}")
                continue

        if not all_chunks:
            threshold = self.settings.get("quality_threshold", 0.7)
            raise ValueError(
                f"No quality chunks could be created. Try lowering quality_threshold from {threshold} or check PDF content.")

        logger.info(f"Created {len(all_chunks)} chunks from {len(processed_results)} documents")

        # Deduplicate based on settings
        return self._deduplicate_chunks(all_chunks)

    def _calculate_chunk_quality(self, text: str) -> float:
        """Calculate chunk quality score using settings parameters."""
        if len(text.strip()) < 50:
            return 0.0

        quality = 1.0
        word_count = len(text.split())

        # Length penalties
        if word_count < 10:
            quality *= 0.5
        elif len(text) > 2000:
            quality *= 0.8

        # Content boost for instructional text
        if any(word in text.lower() for word in ['install', 'setup', 'configure', 'use', 'step']):
            quality *= 1.1

        # Special character penalty
        special_ratio = len([c for c in text if not c.isalnum() and c not in ' \n.,!?;:-']) / len(text)
        if special_ratio > 0.3:
            quality *= 0.6

        return min(quality, 1.0)

    def query_vectorstore(self, path: str, query: str, top_k: int = 5,
                          language_filter: str = None, auto_translate: bool = True) -> List[Dict]:
        """Advanced query with settings-based configuration."""
        vectorstore = FAISS.load_local(path, self.get_embeddings_model(),
                                       allow_dangerous_deserialization=True)

        # Auto-translate Dutch queries if enabled
        original_query = query
        if auto_translate and self.settings.get("auto_translate", True) and self._detect_language(query) == "nl":
            try:
                query = self.document_processor.translate_to_english(query, "nl")
                logger.info(f"Translated: '{original_query}' → '{query}'")
            except:
                pass

        # Search with higher k for reranking
        search_k = min(top_k * 3, 50)
        docs_with_scores = vectorstore.similarity_search_with_score(query, k=search_k)

        # Apply language filter
        if language_filter:
            docs_with_scores = [(doc, score) for doc, score in docs_with_scores
                                if doc.metadata.get("detected_language") == language_filter]

        # Extract and structure content
        results = []
        for doc, score in docs_with_scores[:top_k]:
            content_analysis = self._analyze_content_structure(doc.page_content)

            result = {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
                "relevance": self._calculate_relevance(doc.page_content, query),
                "original_query": original_query,
                "document_language": doc.metadata.get("detected_language", "unknown"),

                # Enhanced structured content
                "structured_content": content_analysis,
                "tables": content_analysis.get("tables", []),
                "images": content_analysis.get("images", []),
                "has_tables": len(content_analysis.get("tables", [])) > 0,
                "has_images": len(content_analysis.get("images", [])) > 0,
            }
            results.append(result)

        return sorted(results, key=lambda x: x["score"])[:top_k]

    def _analyze_content_structure(self, content: str) -> Dict[str, Any]:
        """Analyze content to extract structured tables and images."""
        analysis = {
            "tables": [],
            "images": [],
            "sections": [],
            "content_type": "text"
        }

        # Extract tables
        table_patterns = [
            r'### 📊 Tabel[^:]*:(.*?)(?=\n###|\n\n\n|\Z)',
            r'### Tabel[^:]*:(.*?)(?=\n###|\n\n\n|\Z)',
        ]

        for pattern in table_patterns:
            matches = re.finditer(pattern, content, re.DOTALL | re.IGNORECASE)
            for match in matches:
                table_content = match.group(1).strip()
                if table_content:
                    structured_table = self._parse_table_content(table_content)
                    if structured_table:
                        analysis["tables"].append(structured_table)

        # Extract images
        image_patterns = [
            r'### 🖼️ Afbeelding[^:]*:(.*?)(?=\n###|\n\n\n|\Z)',
            r'### Afbeelding[^:]*:(.*?)(?=\n###|\n\n\n|\Z)',
        ]

        for pattern in image_patterns:
            matches = re.finditer(pattern, content, re.DOTALL | re.IGNORECASE)
            for match in matches:
                image_content = match.group(1).strip()
                if image_content:
                    analysis["images"].append({
                        "description": image_content,
                        "type": "image_description"
                    })

        # Determine content type
        if analysis["tables"]:
            analysis["content_type"] = "contains_tables"
        if analysis["images"]:
            analysis["content_type"] = "contains_images" if not analysis["tables"] else "contains_both"

        return analysis

    def _parse_table_content(self, table_text: str) -> Dict[str, Any]:
        """Parse table text into structured format."""
        lines = [line.strip() for line in table_text.split('\n') if line.strip()]

        if not lines:
            return None

        table_data = {
            "headers": [],
            "rows": [],
            "raw_text": table_text,
            "format": "markdown"
        }

        # Check for markdown table format
        if '|' in table_text:
            markdown_table = self._parse_markdown_table(lines)
            if markdown_table:
                return markdown_table

        # Check for other delimited formats
        delimited_table = self._parse_delimited_table(lines)
        if delimited_table:
            return delimited_table

        # Fallback to raw text
        return {
            "raw_text": table_text,
            "format": "unstructured",
            "headers": [],
            "rows": []
        }

    def _parse_markdown_table(self, lines: List[str]) -> Dict[str, Any]:
        """Parse markdown format table."""
        table_lines = [line for line in lines if '|' in line]

        if len(table_lines) < 2:
            return None

        # Extract headers (first line)
        headers = [cell.strip() for cell in table_lines[0].split('|') if cell.strip()]

        # Skip separator line (second line with ---)
        data_lines = table_lines[2:] if len(table_lines) > 2 else []

        rows = []
        for line in data_lines:
            cells = [cell.strip() for cell in line.split('|') if cell.strip()]
            if len(cells) >= len(headers):
                rows.append(cells[:len(headers)])

        return {
            "headers": headers,
            "rows": rows,
            "format": "markdown",
            "raw_text": '\n'.join(table_lines)
        }

    def _parse_delimited_table(self, lines: List[str]) -> Dict[str, Any]:
        """Parse delimited table (tab, comma, etc.)."""
        if len(lines) < 2:
            return None

        # Try different delimiters
        delimiters = ['\t', ',', ';', '  ']

        for delimiter in delimiters:
            if delimiter in lines[0]:
                headers = [cell.strip() for cell in lines[0].split(delimiter)]
                if len(headers) > 1:
                    rows = []
                    for line in lines[1:]:
                        cells = [cell.strip() for cell in line.split(delimiter)]
                        if len(cells) >= len(headers):
                            rows.append(cells[:len(headers)])

                    if rows:
                        return {
                            "headers": headers,
                            "rows": rows,
                            "format": "delimited",
                            "delimiter": delimiter,
                            "raw_text": '\n'.join(lines)
                        }

        return None

    def _detect_language(self, text: str) -> str:
        """Simple language detection for Dutch/English."""
        dutch_words = {"het", "de", "een", "van", "is", "en", "voor", "met", "hoe", "wat"}
        english_words = {"the", "of", "and", "to", "in", "is", "you", "how", "what"}

        words = set(text.lower().split())
        dutch_score = len(words & dutch_words)
        english_score = len(words & english_words)

        return "nl" if dutch_score > english_score else "en"

    def _calculate_relevance(self, text: str, query: str) -> float:
        """Calculate text relevance to query."""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        return len(query_words & text_words) / len(query_words) if query_words else 0

    def _format_db_name(self, name: str) -> str:
        """Format database name with timestamp."""
        clean_name = "".join(c if c.isalnum() or c in '-_' else '_' for c in name)
        date_str = datetime.datetime.now().strftime("%Y%m%d")
        return f"{clean_name}_{date_str}"

    def _get_processed_files(self, db_path: str) -> Set[str]:
        """Get list of already processed files."""
        metadata_file = os.path.join(db_path, "metadata.json")
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, 'r') as f:
                    return set(json.load(f).get("processed_files", []))
            except:
                pass
        return set()

    def _save_metadata(self, db_path: str, pdf_files: List[UploadedFileMimic],
                       chunks: List[Dict], start_time: float):
        """Save vectorstore metadata."""
        processing_time = time.time() - start_time

        metadata = {
            "created": datetime.datetime.now().isoformat(),
            "processing_time": processing_time,
            "processed_files": [f.name for f in pdf_files],
            "total_chunks": len(chunks),
            "languages": list(set(c.get("metadata", {}).get("detected_language", "unknown")
                                  for c in chunks)),
            "cache_stats": {
                "hits": self.stats["cache_hits"],
                "misses": self.stats["cache_misses"]
            },
            "settings_used": {
                "quality_threshold": self.settings.get("quality_threshold"),
                "chunk_size": self.settings.get("chunk_size"),
                "device": self.settings.get("device"),
                "enable_deduplication": self.settings.get("enable_deduplication"),
                "extract_images": self.settings.get("extract_images")
            }
        }

        with open(os.path.join(db_path, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)

    def get_statistics(self, db_path: str = None) -> Dict:
        """Get comprehensive statistics."""
        stats = {
            "system": {
                "device": self.settings["device"],
                "cache_enabled": self.settings["enable_caching"],
                "workers": self.settings["max_workers"],
                "image_extraction": self.settings.get("extract_images", False)
            },
            "performance": self.stats.copy()
        }

        if db_path and os.path.exists(os.path.join(db_path, "metadata.json")):
            with open(os.path.join(db_path, "metadata.json"), 'r') as f:
                stats["database"] = json.load(f)

        return stats

    def list_databases(self) -> List[Dict[str, Any]]:
        """Return a list of available FAISS vectorstores with metadata."""
        databases = []

        try:
            # Check if the database directory exists
            if not os.path.exists(self.settings["database_directory"]):
                logger.info(f"Database directory doesn't exist: {self.settings['database_directory']}")
                return databases

            # Walk through all subdirectories (categories)
            for root, dirs, files in os.walk(self.settings["database_directory"]):
                # Look for FAISS index files
                if "index.faiss" in files:
                    db_path = root

                    # Extract category and name from path
                    rel_path = os.path.relpath(db_path, self.settings["database_directory"])
                    path_parts = rel_path.split(os.sep)

                    if len(path_parts) >= 2:
                        category = path_parts[0]
                        db_name = path_parts[1]
                    else:
                        category = "default"
                        db_name = path_parts[0] if path_parts else "unknown"

                    # Load metadata if available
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
                        db_size_mb = db_size_mb / (1024 * 1024)  # Convert to MB
                    except:
                        db_size_mb = 0

                    # Create database info
                    db_info = {
                        "name": db_name,
                        "category": category,
                        "path": db_path,
                        "processed_files": metadata.get("processed_files", []),
                        "total_chunks": metadata.get("total_chunks", 0),
                        "languages": metadata.get("languages", []),
                        "created_timestamp": metadata.get("created", "Unknown"),
                        "processing_time": metadata.get("processing_time", 0),
                        "database_size_mb": db_size_mb,
                        "cache_stats": metadata.get("cache_stats", {}),
                        "settings_used": metadata.get("settings_used", {})
                    }

                    databases.append(db_info)

            # Sort by creation time (newest first)
            databases.sort(key=lambda x: x.get("created_timestamp", ""), reverse=True)

            logger.info(f"Found {len(databases)} FAISS databases")
            return databases

        except Exception as e:
            logger.error(f"Error listing databases: {e}")
            return []

    def cleanup(self):
        """Clean up resources."""
        self._embedding_cache.clear()
        self._embeddings_model = None
        gc.collect()
        if cuda.is_available():
            cuda.empty_cache()
        logger.info("✓ Cleanup completed")

    def update_settings(self, new_settings: Dict[str, Any]):
        """Update settings at runtime."""
        self.settings.update(new_settings)
        logger.info(f"Updated {len(new_settings)} settings")

        # Reload settings manager
        settings_manager = get_settings(reload=True)
        self.settings = load_component_settings("VectorStoreManager", new_settings)