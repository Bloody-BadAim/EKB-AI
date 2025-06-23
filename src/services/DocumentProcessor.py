#!/usr/bin/env python3
"""
Enhanced DocumentProcessor with comprehensive caching support
Integrates with CacheManager for multi-level caching of PDF processing
"""

import base64
import os
import re
import datetime
import logging
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any, Optional
import warnings
import json
import unicodedata
import time
import hashlib

# Unstructured imports
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Table, Image, Title, Header, NarrativeText, ListItem
from unstructured.cleaners.core import clean_extra_whitespace, clean_non_ascii_chars

# Optional imports
try:
    from langdetect import detect

    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    from PIL import Image as PILImage
    import fitz  # PyMuPDF

    PIL_AVAILABLE = True
    PYMUPDF_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    PYMUPDF_AVAILABLE = False

from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.utils.SettingsManager import load_component_settings

# Import our cache manager
try:
    from src.utils.CacheManager import get_cache_manager

    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False
    print("⚠️ CacheManager not available - caching disabled")

# Suppress warnings
warnings.filterwarnings("ignore", message="CropBox missing")
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Enhanced document processor with comprehensive caching."""

    def __init__(self, custom_settings: Optional[Dict[str, Any]] = None):
        """Initialize DocumentProcessor with caching support."""
        self.settings = load_component_settings("DocumentProcessor", custom_settings)

        # Ensure key settings are available
        defaults = {
            "extract_images": True,
            "include_images": True,
            "include_tables": True,
            "chunk_size": 2024,
            "chunk_overlap": 400,
            "min_chunk_size": 200,
            "combine_text_under_n_chars": 500,
            "clean_text": True,
            "auto_detect_language": True,
            "ocr_strategy": "auto",
            "enable_caching": True,
            "cache_directory": "cache"
        }

        for key, value in defaults.items():
            if key not in self.settings:
                self.settings[key] = value

        # Initialize cache manager if available
        self.cache_manager = None
        if CACHE_AVAILABLE and self.settings.get("enable_caching", True):
            try:
                self.cache_manager = get_cache_manager(
                    cache_dir=self.settings.get("cache_directory", "cache"),
                    settings=self.settings
                )
                logger.info("✅ Caching enabled with CacheManager")
            except Exception as e:
                logger.warning(f"Failed to initialize cache manager: {e}")
                self.cache_manager = None

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings["chunk_size"],
            chunk_overlap=self.settings["chunk_overlap"],
            separators=["\n\n\n", "\n\n", "\n# ", "\n## ", "\n", ". ", "! ", "? ", " ", ""]
        )

        # Processing statistics
        self.stats = {
            "files_processed": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_processing_time": 0.0,
            "average_processing_time": 0.0
        }

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """Process PDF with comprehensive caching support."""
        start_time = time.time()

        logger.info(f"🔄 Processing: {pdf_file.name}")

        # Read file content
        pdf_file.seek(0)
        pdf_content = pdf_file.read()
        pdf_file.seek(0)

        # Basic validation
        if len(pdf_content) < 100:
            raise ValueError(f"PDF file {pdf_file.name} is too small or empty")
        if not pdf_content.startswith(b'%PDF'):
            raise ValueError(f"File {pdf_file.name} does not appear to be a valid PDF")

        # Create file metadata
        metadata = {
            "filename": pdf_file.name,
            "filesize": len(pdf_content),
            "processed_date": datetime.datetime.now().isoformat(),
        }

        # Check cache first
        if self.cache_manager:
            cached_result = self.cache_manager.get_cached_file_processing(pdf_content, pdf_file.name)
            if cached_result:
                processing_time = time.time() - start_time
                logger.info(f"⚡ Cache HIT for {pdf_file.name} ({processing_time:.2f}s)")

                self.stats["cache_hits"] += 1
                self.stats["files_processed"] += 1
                self._update_processing_stats(processing_time)

                # Update metadata timestamp
                cached_result["metadata"]["last_accessed"] = datetime.datetime.now().isoformat()
                return cached_result

        # Cache miss - process the file
        logger.info(f"💾 Cache MISS for {pdf_file.name} - processing...")
        self.stats["cache_misses"] += 1

        try:
            with BytesIO(pdf_content) as pdf_stream:
                # Extract content with tables and images
                logger.info(f"🔍 Extracting content from {pdf_file.name}")
                elements = self._extract_content(pdf_stream)

                # Process into multimodal chunks
                logger.info(f"🧩 Creating multimodal chunks for {pdf_file.name}")
                processed_chunks = self._create_multimodal_chunks(elements)

                # Extract full text
                full_text = "\n\n".join(chunk["text"] for chunk in processed_chunks if chunk["text"])

                # Detect language
                language = "unknown"
                if self.settings.get("auto_detect_language", True):
                    language = self._detect_language(full_text)
                metadata["detected_language"] = language

                # Collect all tables and images
                all_tables = []
                all_images = []

                for chunk in processed_chunks:
                    all_tables.extend(chunk.get("tables", []))
                    all_images.extend(chunk.get("images", []))

                processing_time = time.time() - start_time

                # Create final result
                result = {
                    "text": full_text,
                    "tables": all_tables,
                    "images": all_images,
                    "chunks": processed_chunks,
                    "metadata": metadata,
                    "processing_time": processing_time,
                    "cache_status": "miss"
                }

                # Cache the result
                if self.cache_manager:
                    try:
                        cache_success = self.cache_manager.cache_file_processing(
                            pdf_content, pdf_file.name, result
                        )
                        if cache_success:
                            logger.info(f"💾 Cached processing result for {pdf_file.name}")
                        else:
                            logger.warning(f"⚠️ Failed to cache result for {pdf_file.name}")
                    except Exception as e:
                        logger.warning(f"Cache save failed for {pdf_file.name}: {e}")

                logger.info(f"✅ Processed {pdf_file.name}: {len(processed_chunks)} chunks, "
                            f"{len(all_tables)} tables, {len(all_images)} images ({processing_time:.2f}s)")

                self.stats["files_processed"] += 1
                self._update_processing_stats(processing_time)

                return result

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ Error processing {pdf_file.name}: {e}")
            self.stats["files_processed"] += 1
            self._update_processing_stats(processing_time)

            return {
                "text": "",
                "tables": [],
                "images": [],
                "chunks": [],
                "metadata": metadata,
                "processing_time": processing_time,
                "cache_status": "error"
            }

    def _update_processing_stats(self, processing_time: float):
        """Update processing statistics."""
        self.stats["total_processing_time"] += processing_time
        if self.stats["files_processed"] > 0:
            self.stats["average_processing_time"] = (
                    self.stats["total_processing_time"] / self.stats["files_processed"]
            )

    def _extract_content(self, pdf_stream: BytesIO) -> List[Any]:
        """Extract content from PDF with proper image and table extraction."""
        pdf_stream.seek(0)

        # Core parameters for extraction
        base_params = {
            "extract_images_in_pdf": True,
            "extract_image_block_types": ["Image", "Table"],
            "extract_image_block_to_payload": True,
            "extract_image_block_output_dir": None,
            "infer_table_structure": True,
            "include_page_breaks": False,
            "strategy": "hi_res",
            "model_name": "yolox",
            "skip_infer_table_types": [],
            "pdf_infer_table_structure": True,
            "languages": ["nld", "eng"],
        }

        try:
            elements = partition_pdf(file=pdf_stream, **{**base_params})

            if elements:
                logger.debug(f"Successfully extracted {len(elements)} elements using hi_res strategy")
                elements = self._combine_small_text_elements(elements)
                return elements

        except Exception as e:
            logger.warning(f"Hi_res strategy failed: {e}")

        # Fallback to fast strategy
        try:
            pdf_stream.seek(0)
            strategy_params = {
                "strategy": "fast",
                "max_characters": self.settings.get("chunk_size", 2000),
                "new_after_n_chars": int(self.settings.get("chunk_size", 2000) * 0.9),
                "combine_text_under_n_chars": 200,
                "multipage_sections": True,
            }

            elements = partition_pdf(file=pdf_stream, **{**base_params, **strategy_params})

            if elements:
                logger.debug(f"Successfully extracted {len(elements)} elements using fast strategy")
                return elements

        except Exception as e:
            logger.error(f"Fast strategy also failed: {e}")

        raise Exception("All extraction strategies failed")

    def _create_multimodal_chunks(self, elements: List[Any]) -> List[Dict[str, Any]]:
        """Create chunks with context-aware image descriptions."""
        chunks = []
        current_chunk = {
            "text": "",
            "tables": [],
            "images": [],
            "metadata": {}
        }

        current_section = ""

        for i, element in enumerate(elements):
            element_text = getattr(element, "text", "").strip()

            # Track section headers
            if isinstance(element, (Title, Header)):
                current_section = element_text
                if current_chunk["text"] or current_chunk["tables"] or current_chunk["images"]:
                    chunks.append(current_chunk)
                    current_chunk = {
                        "text": "",
                        "tables": [],
                        "images": [],
                        "metadata": {"section": element_text}
                    }
                else:
                    current_chunk["metadata"]["section"] = element_text
                continue

            # Handle images with context
            elif isinstance(element, Image) and self.settings.get("include_images", True):
                # Get surrounding context
                surrounding_context = self._get_surrounding_context(elements, i, context_range=2)

                # Process image with context
                image_data = self._process_image_element(element)
                if image_data:
                    # Update description with context
                    improved_description = self._improve_image_description(
                        element,
                        surrounding_context=surrounding_context,
                        section_context=current_section
                    )
                    image_data["description"] = improved_description

                    current_chunk["images"].append(image_data)
                    current_chunk["text"] += f"\n[Image {len(current_chunk['images'])}: {improved_description}]\n"
                continue

            # Handle tables
            elif isinstance(element, Table) and self.settings.get("include_tables", True):
                table_data = self._process_table_element(element)
                if table_data:
                    current_chunk["tables"].append(table_data)
                    current_chunk["text"] += f"\n[Table {len(current_chunk['tables'])}: See attached table data]\n"
                continue

            # Handle regular text
            if element_text:
                if self.settings.get("clean_text", True):
                    element_text = self._clean_text(element_text)
                current_chunk["text"] += "\n" + element_text

            # Check if we need to split chunk
            if len(current_chunk["text"]) > self.settings["chunk_size"]:
                if current_chunk["text"].strip() or current_chunk["tables"] or current_chunk["images"]:
                    chunks.append(current_chunk)

                current_chunk = {
                    "text": "",
                    "tables": [],
                    "images": [],
                    "metadata": current_chunk["metadata"].copy()
                }

        # Don't forget the last chunk
        if current_chunk["text"].strip() or current_chunk["tables"] or current_chunk["images"]:
            chunks.append(current_chunk)

        return chunks

    def _combine_small_text_elements(self, elements: List[Any]) -> List[Any]:
        """Combine consecutive small text elements into larger ones."""
        if not elements:
            return elements

        combined = []
        text_buffer = []

        for element in elements:
            element_text = getattr(element, "text", "").strip()

            # If it's a small text element, add to buffer
            if (isinstance(element, (NarrativeText, ListItem)) and
                    element_text and
                    len(element_text) < 100):  # Small text threshold

                text_buffer.append(element_text)

            else:
                # Flush buffer if we have accumulated text
                if text_buffer:
                    # Create combined text element
                    combined_text = "\n".join(text_buffer)
                    if combined_text.strip():
                        # Create a new NarrativeText element with combined content
                        combined_element = NarrativeText(text=combined_text)
                        combined.append(combined_element)
                    text_buffer = []

                # Add the current element
                if element_text or not isinstance(element, (NarrativeText, ListItem)):
                    combined.append(element)

        # Don't forget remaining buffer
        if text_buffer:
            combined_text = "\n".join(text_buffer)
            if combined_text.strip():
                combined_element = NarrativeText(text=combined_text)
                combined.append(combined_element)

        return combined

    def _improve_image_description(self, element, surrounding_context="", section_context="") -> str:
        """Improve image descriptions with fast pattern matching."""

        # Get raw text from element
        raw_text = getattr(element, 'text', '') or ""

        # Combine all context for analysis
        full_context = f"{raw_text} {surrounding_context} {section_context}".lower()

        # Dutch washing machine manual patterns (ordered by specificity)
        patterns = [
            # Installation & Setup
            (['installatie', 'installation', 'opstelling', 'plaatsing'], 'Installation or setup diagram'),
            (['aansluiting', 'connection', 'aansluiten', 'verbinding'], 'Connection or wiring diagram'),
            (['uitpakken', 'unpack', 'verwijderen', 'remove'], 'Unpacking or removal instructions'),

            # Safety & Warnings
            (['waarschuwing', 'warning', 'voorzichtig', 'caution', 'gevaar'], 'Safety warning or caution'),
            (['verboden', 'niet', 'forbidden', 'avoid'], 'What not to do - restrictions'),

            # Parts & Components
            (['onderdelen', 'parts', 'componenten', 'accessoires'], 'Parts or components overview'),
            (['filter', 'deur', 'door', 'lade', 'drawer'], 'Component detail or part'),
            (['motor', 'pomp', 'pump', 'slang', 'hose'], 'Internal component or mechanism'),

            # Operation & Programs
            (['programma', 'program', 'cyclus', 'cycle', 'instelling'], 'Program or cycle settings'),
            (['bedieningspaneel', 'control', 'knoppen', 'buttons'], 'Control panel or interface'),
            (['display', 'scherm', 'screen', 'led'], 'Display or indicator explanation'),

            # Maintenance & Care
            (['onderhoud', 'maintenance', 'reiniging', 'cleaning'], 'Maintenance or cleaning instructions'),
            (['probleem', 'problem', 'storing', 'fout', 'error'], 'Troubleshooting or error codes'),

            # Washing Machine Specific
            (['was', 'wash', 'centrifuge', 'spoelen', 'rinse'], 'Washing process or cycle'),
            (['wasmiddel', 'detergent', 'verzachter', 'softener'], 'Detergent or chemical usage'),
            (['temperatuur', 'temperature', 'graden', 'degrees'], 'Temperature settings'),

            # Model Numbers (your specific case)
            (['wf86', 'wf85', 'wf84'], 'Washing machine model overview'),
        ]

        # Check patterns in order of specificity
        for keywords, description in patterns:
            if any(keyword in full_context for keyword in keywords):
                return description

        # Fallback: try to extract meaningful words
        meaningful_words = self._extract_meaningful_words(raw_text)
        if meaningful_words:
            return f"Diagram: {' '.join(meaningful_words[:3])}"

        return "Technical diagram or illustration"

    def _extract_meaningful_words(self, text: str) -> List[str]:
        """Extract meaningful words from text (filter out model numbers, etc.)"""
        if not text:
            return []

        words = text.lower().split()

        # Filter out meaningless content
        meaningful = []
        for word in words:
            # Skip if too short, all caps model numbers, or common noise
            if (len(word) > 3 and
                    not word.isupper() and
                    not word.startswith('wf') and
                    word.isalpha()):
                meaningful.append(word)

        return meaningful[:5]  # Limit to 5 words

    def _get_surrounding_context(self, elements: List[Any], image_index: int, context_range: int = 2) -> str:
        """Get text from elements before and after the image for context."""
        context_parts = []

        # Get context before image
        start_idx = max(0, image_index - context_range)
        for i in range(start_idx, image_index):
            if i < len(elements):
                text = getattr(elements[i], 'text', '') or ""
                if text.strip():
                    context_parts.append(text.strip()[:100])  # Limit length

        # Get context after image
        end_idx = min(len(elements), image_index + context_range + 1)
        for i in range(image_index + 1, end_idx):
            if i < len(elements):
                text = getattr(elements[i], 'text', '') or ""
                if text.strip():
                    context_parts.append(text.strip()[:100])  # Limit length

        return " ".join(context_parts)

    def _process_table_element(self, table_element: Table) -> Optional[Dict[str, Any]]:
        """Process a table element into structured format."""
        try:
            # Try to get HTML representation first
            if hasattr(table_element, 'metadata') and hasattr(table_element.metadata, 'text_as_html'):
                html_content = table_element.metadata.text_as_html
                if html_content:
                    return self._parse_html_table(html_content)

            # Fallback to text parsing
            table_text = getattr(table_element, 'text', '')
            if table_text:
                return self._parse_text_table(table_text)

            return None

        except Exception as e:
            logger.warning(f"Error processing table: {e}")
            return None

    def _parse_html_table(self, html_content: str) -> Optional[Dict[str, Any]]:
        """Parse HTML table to structured format."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')

            table = soup.find('table')
            if not table:
                return None

            headers = []
            rows = []

            # Extract headers
            header_row = table.find('tr')
            if header_row:
                header_cells = header_row.find_all(['th', 'td'])
                headers = [cell.get_text(strip=True) for cell in header_cells]

            # Extract data rows
            all_rows = table.find_all('tr')
            data_rows = all_rows[1:] if headers else all_rows

            for row in data_rows:
                cells = row.find_all(['td', 'th'])
                row_data = [cell.get_text(strip=True) for cell in cells]
                if row_data:
                    rows.append(row_data)

            return {
                "headers": headers,
                "rows": rows,
                "format": "structured",
                "raw_html": html_content
            }

        except Exception as e:
            logger.warning(f"HTML table parsing failed: {e}")
            return None

    def _parse_text_table(self, table_text: str) -> Dict[str, Any]:
        """Parse text table into structured format."""
        lines = [line.strip() for line in table_text.split('\n') if line.strip()]

        if len(lines) < 2:
            return {
                "raw_text": table_text,
                "format": "text",
                "headers": [],
                "rows": []
            }

        # Try to detect delimiter
        delimiters = ['\t', '|', ',', ';', '  ']
        best_delimiter = None
        max_consistency = 0

        for delimiter in delimiters:
            counts = [line.count(delimiter) for line in lines[:5]]
            if counts and min(counts) > 0:
                consistency = min(counts) / max(counts) if max(counts) > 0 else 0
                if consistency > max_consistency:
                    max_consistency = consistency
                    best_delimiter = delimiter

        if best_delimiter:
            headers = [cell.strip() for cell in lines[0].split(best_delimiter)]
            rows = []

            for line in lines[1:]:
                cells = [cell.strip() for cell in line.split(best_delimiter)]
                if cells:
                    rows.append(cells)

            return {
                "headers": headers,
                "rows": rows,
                "format": "structured",
                "delimiter": best_delimiter,
                "raw_text": table_text
            }

        return {
            "raw_text": table_text,
            "format": "text",
            "headers": [],
            "rows": []
        }

    def _process_image_element(self, image_element: Image) -> Optional[Dict[str, Any]]:
        """Process an image element into base64 format."""
        try:
            image_data = {
                "type": "extracted_image",
                "format": "base64",
                "description": getattr(image_element, 'text', '') or "Extracted image"
            }

            # Add metadata if available
            if hasattr(image_element, 'metadata'):
                meta = image_element.metadata
                image_data.update({
                    "page_number": getattr(meta, 'page_number', 'unknown'),
                    "coordinates": getattr(meta, 'coordinates', None),
                })

            base64_data = None

            # Method 1: Check metadata for image_base64
            if hasattr(image_element, 'metadata'):
                metadata = image_element.metadata
                if hasattr(metadata, 'image_base64') and metadata.image_base64:
                    base64_data = metadata.image_base64

            # Method 2: Direct image attribute
            if not base64_data and hasattr(image_element, "image") and image_element.image:
                buffered = BytesIO()
                image_element.image.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                base64_data = img_str

            # Add base64 data if found
            if base64_data:
                # Ensure proper data URL format
                if not base64_data.startswith('data:image'):
                    image_data["base64"] = f"data:image/png;base64,{base64_data}"
                else:
                    image_data["base64"] = base64_data

                return image_data
            else:
                return None

        except Exception as e:
            logger.warning(f"Error processing image: {e}")
            return None

    def _clean_text(self, text: str) -> str:
        """Clean text with unstructured cleaners and custom rules."""
        if not text:
            return ""

        # Normalize unicode to replace accented characters with ASCII equivalents
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')

        # Remove control characters (ASCII 0-31 and 127)
        text = re.sub(r'[\x00-\x1F\x7F]', '', text)

        # Apply unstructured cleaners
        text = clean_extra_whitespace(text)

        # Custom cleaning
        text = re.sub(r'[|]{2,}', ' ', text)
        text = re.sub(r'[-]{3,}', '---', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)

        return text.strip()

    def _detect_language(self, text: str) -> str:
        """Detect document language with better accuracy for Dutch/English/French."""
        if not text:
            return "unknown"

        if LANGDETECT_AVAILABLE and self.settings.get("auto_detect_language", True):
            try:
                detected = detect(text[:1000])
                if detected == "de":
                    detected = "nl"
                elif detected not in ["nl", "en"]:
                    detected = "en"
                return detected
            except:
                pass

        # Fallback to word-based detection
        dutch_words = {"het", "de", "een", "van", "is", "en", "voor", "met"}
        english_words = {"the", "of", "and", "to", "in", "is", "use", "install"}

        words = set(text.lower().split()[:100])
        dutch_score = len(words & dutch_words)
        english_score = len(words & english_words)

        return "nl" if dutch_score > english_score else "en"

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get detailed processing statistics including cache performance."""
        cache_stats = {}
        if self.cache_manager:
            cache_stats = self.cache_manager.get_cache_stats()

        total_requests = self.stats["cache_hits"] + self.stats["cache_misses"]
        cache_hit_rate = (self.stats["cache_hits"] / total_requests) if total_requests > 0 else 0

        return {
            "processing": self.stats.copy(),
            "cache_hit_rate": cache_hit_rate,
            "cache_manager_stats": cache_stats,
            "caching_enabled": self.cache_manager is not None
        }

    def clear_cache(self, cache_type: str = "all"):
        """Clear processing cache."""
        if self.cache_manager:
            self.cache_manager.clear_cache(cache_type)
            logger.info(f"Cleared {cache_type} cache")
        else:
            logger.warning("No cache manager available")