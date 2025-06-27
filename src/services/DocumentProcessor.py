#!/usr/bin/env python3
import base64
import os
import re
import datetime
import logging
import hashlib
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any, Optional
import warnings
import json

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

# Suppress warnings
warnings.filterwarnings("ignore", message="CropBox missing")
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Streamlined document processor focused on reliable extraction."""

    def __init__(self, custom_settings: Optional[Dict[str, Any]] = None):
        """Initialize DocumentProcessor with settings."""
        self.settings = load_component_settings("DocumentProcessor", custom_settings)

        # Image deduplication tracking
        self.seen_image_hashes = {}
        self.image_counter = 0

        # Ensure key settings are available
        defaults = {
            "extract_images": True,
            "include_images": True,
            "include_tables": True,
            "chunk_size": 4048,
            "chunk_overlap": 800,
            "min_chunk_size": 600,
            "combine_text_under_n_chars": 800,
            "clean_text": True,
            "auto_detect_language": True,
            "ocr_strategy": "auto"
        }

        for key, value in defaults.items():
            if key not in self.settings:
                self.settings[key] = value

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings["chunk_size"],
            chunk_overlap=self.settings["chunk_overlap"],
            separators=["\n\n\n", "\n\n", "\n# ", "\n## ", "\n### ", "\n", ". ", "! ", "? ", " ", ""]
        )

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """Process PDF and return structured multimodal content."""
        logger.info(f"Processing: {pdf_file.name}")

        metadata = {
            "filename": pdf_file.name,
            "filesize": len(pdf_file.read()),
            "processed_date": datetime.datetime.now().isoformat(),
        }

        pdf_file.seek(0)

        try:
            pdf_content = pdf_file.read()

            if len(pdf_content) < 100:
                raise ValueError(f"PDF file {pdf_file.name} is too small or empty")
            if not pdf_content.startswith(b'%PDF'):
                raise ValueError(f"File {pdf_file.name} does not appear to be a valid PDF")

            with BytesIO(pdf_content) as pdf_stream:
                # Extract content with tables and images
                elements = self._extract_content(pdf_stream)

                # Process into multimodal chunks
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

                logger.info(f"Processed {pdf_file.name}: {len(processed_chunks)} chunks, "
                            f"{len(all_tables)} tables, {len(all_images)} images")

                # Log deduplication stats
                if hasattr(self, 'seen_image_hashes'):
                    logger.info(
                        f"Image deduplication: {len(all_images)} references -> {len(self.seen_image_hashes)} unique images")

                return {
                    "text": full_text,
                    "tables": all_tables,
                    "images": all_images,
                    "chunks": processed_chunks,
                    "metadata": metadata,
                }

        except Exception as e:
            logger.error(f"Error processing {pdf_file.name}: {e}")
            return {
                "text": "",
                "tables": [],
                "images": [],
                "chunks": [],
                "metadata": metadata,
            }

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
                logger.info(f"Successfully extracted {len(elements)} elements using hi_res strategy")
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
                logger.info(f"Successfully extracted {len(elements)} elements using fast strategy")
                return elements

        except Exception as e:
            logger.error(f"Fast strategy also failed: {e}")

        raise Exception("All extraction strategies failed")

    def _create_multimodal_chunks(self, elements: List[Any]) -> List[Dict[str, Any]]:
        """Create chunks with better content association — prevents orphaned media."""
        chunks = []
        current_chunk = {
            "text": "",
            "tables": [],
            "images": [],
            "metadata": {}
        }

        current_section = ""
        MIN_CHUNK_LENGTH = self.settings.get("min_chunk_size", 500)

        grouped_elements = self._group_related_elements(elements)

        for group in grouped_elements:
            group_text = ""
            group_tables = []
            group_images = []

            for element in group:
                element_text = getattr(element, "text", "").strip()

                if isinstance(element, (Title, Header)):
                    current_section = element_text
                    if current_chunk["text"]:
                        current_chunk["text"] += f"\n\n## {element_text}\n\n"
                    else:
                        current_chunk["text"] = f"## {element_text}\n\n"
                    current_chunk["metadata"]["section"] = element_text

                elif isinstance(element, Image) and self.settings.get("include_images", True):
                    image_data = self._process_image_element(element)
                    if image_data:
                        image_data["description"] = self._improve_image_description(element, "", current_section)
                        group_images.append(image_data)
                        group_text += f"\n[Image: {image_data['description']}]\n"

                elif isinstance(element, Table) and self.settings.get("include_tables", True):
                    table_data = self._process_table_element(element)
                    if table_data:
                        group_tables.append(table_data)
                        table_summary = self._create_table_summary(table_data)
                        group_text += f"\n[Table: {table_summary}]\n"

                else:
                    if element_text:
                        if self.settings.get("clean_text", True):
                            element_text = self._clean_text(element_text)
                        group_text += "\n" + element_text

            # Add to current chunk
            current_chunk["text"] += group_text
            current_chunk["tables"].extend(group_tables)
            current_chunk["images"].extend(group_images)

            # Only finalize if it's large AND ends well
            if len(current_chunk["text"]) >= MIN_CHUNK_LENGTH and self._is_paragraph_end(current_chunk["text"]):
                chunks.append(current_chunk)
                current_chunk = {
                    "text": "",
                    "tables": [],
                    "images": [],
                    "metadata": {"section": current_section}
                }

        # Final leftover chunk
        if current_chunk["text"].strip() or current_chunk["tables"] or current_chunk["images"]:
            chunks.append(current_chunk)

        # Merge media-only chunks
        final_chunks = self._fix_orphaned_media_chunks(chunks)

        logger.info(f"Chunking: {len(elements)} elements → {len(chunks)} initial → {len(final_chunks)} final chunks")
        return final_chunks

    def _is_paragraph_end(self, text: str) -> bool:
        """Detect if the current text likely ends a paragraph."""
        import re
        return bool(re.search(r'[\.\!\?…]\s*(\n|$)', text.strip()[-200:]))

    def _group_related_elements(self, elements: List[Any]) -> List[List[Any]]:
        """Group elements that should stay together (text + nearby tables/images)."""
        groups = []
        current_group = []

        for i, element in enumerate(elements):
            element_type = type(element).__name__

            # Start new group on major headers
            if isinstance(element, (Title, Header)) and current_group:
                groups.append(current_group)
                current_group = [element]
            else:
                current_group.append(element)

            # If this is media, try to include nearby text
            if isinstance(element, (Image, Table)):
                # Look ahead for related text (next 2 elements)
                for j in range(i + 1, min(i + 3, len(elements))):
                    next_element = elements[j]
                    if isinstance(next_element, (Title, Header)):
                        break  # Stop at next header
                    if not isinstance(next_element, (Image, Table)):
                        # Include text element that follows media
                        if next_element not in current_group:
                            current_group.append(next_element)

        if current_group:
            groups.append(current_group)

        return groups

    def _fix_orphaned_media_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Fix chunks that are only media by merging with nearby text chunks."""
        fixed_chunks = []

        for i, chunk in enumerate(chunks):
            text_content = chunk.get("text", "").strip()
            has_tables = len(chunk.get("tables", [])) > 0
            has_images = len(chunk.get("images", [])) > 0

            # Remove media references to check actual text content
            import re
            actual_text = re.sub(r'\[(?:Image|Table|Afbeelding|Tabel):[^\]]+\]', '', text_content).strip()

            # Check if this is an orphaned media chunk (little/no real text but has media)
            is_orphaned_media = (
                    len(actual_text) < 50 and  # Very little actual text
                    (has_tables or has_images)  # But has media
            )

            if is_orphaned_media and fixed_chunks:
                # Merge with previous chunk
                prev_chunk = fixed_chunks[-1]
                prev_chunk["text"] += "\n\n" + chunk["text"]
                prev_chunk["tables"].extend(chunk["tables"])
                prev_chunk["images"].extend(chunk["images"])
                logger.info(f"Merged orphaned media chunk {i} with previous chunk")

            elif is_orphaned_media and i < len(chunks) - 1:
                # Merge with next chunk
                next_chunk = chunks[i + 1]
                next_chunk["text"] = chunk["text"] + "\n\n" + next_chunk["text"]
                next_chunk["tables"] = chunk["tables"] + next_chunk["tables"]
                next_chunk["images"] = chunk["images"] + next_chunk["images"]
                logger.info(f"Merged orphaned media chunk {i} with next chunk")
                # Skip this chunk since it's merged

            else:
                fixed_chunks.append(chunk)

        return fixed_chunks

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

        # Universal patterns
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
        """Parse HTML table to structured format with proper header detection."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')

            table = soup.find('table')
            if not table:
                return None

            headers = []
            rows = []
            all_rows = table.find_all('tr')

            if not all_rows:
                return None

            # Strategy 1: Look for actual <th> elements
            for tr in all_rows:
                th_cells = tr.find_all('th')
                if th_cells:
                    headers = [cell.get_text(strip=True) for cell in th_cells]
                    break

            # Strategy 2: If no <th>, use first row as headers
            if not headers:
                first_row = all_rows[0]
                first_row_cells = first_row.find_all(['td', 'th'])
                if first_row_cells:
                    headers = [cell.get_text(strip=True) for cell in first_row_cells]
                    data_rows = all_rows[1:]
                else:
                    return None
            else:
                # Skip header row when extracting data
                data_rows = []
                header_row_found = False
                for tr in all_rows:
                    if tr.find('th') and not header_row_found:
                        header_row_found = True
                        continue
                    data_rows.append(tr)

            # Extract data rows
            for tr in data_rows:
                cells = tr.find_all(['td', 'th'])
                if cells:
                    row_data = [cell.get_text(strip=True) for cell in cells]
                    if any(cell.strip() for cell in row_data):
                        rows.append(row_data)

            # CRITICAL FIX: Ensure headers match data width
            if rows and headers:
                # Get the most common row width
                row_widths = [len(row) for row in rows]
                most_common_width = max(set(row_widths), key=row_widths.count)

                # Adjust headers to match data width
                if len(headers) < most_common_width:
                    # Add missing headers
                    missing_count = most_common_width - len(headers)
                    for i in range(missing_count):
                        headers.append(f"Column_{len(headers) + 1}")

                elif len(headers) > most_common_width:
                    # Truncate excess headers
                    headers = headers[:most_common_width]

                # Normalize all rows to header width
                normalized_rows = []
                for row in rows:
                    if len(row) < len(headers):
                        # Pad short rows
                        padded_row = row + [""] * (len(headers) - len(row))
                        normalized_rows.append(padded_row)
                    elif len(row) > len(headers):
                        # Truncate long rows
                        normalized_rows.append(row[:len(headers)])
                    else:
                        normalized_rows.append(row)

                return {
                    "headers": headers,
                    "rows": normalized_rows,
                    "format": "structured",
                    "raw_html": html_content
                }

            return None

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
            # Parse all lines
            all_parsed_rows = []
            for line in lines:
                cells = [cell.strip() for cell in line.split(best_delimiter)]
                if cells:
                    all_parsed_rows.append(cells)

            if not all_parsed_rows:
                return self._fallback_text_table(table_text)

            # Get most common column count
            col_counts = [len(row) for row in all_parsed_rows]
            most_common_cols = max(set(col_counts), key=col_counts.count)

            # Use first row as headers
            headers = all_parsed_rows[0][:most_common_cols]

            # Ensure headers match column count
            if len(headers) < most_common_cols:
                for i in range(len(headers), most_common_cols):
                    headers.append(f"Column_{i + 1}")
            elif len(headers) > most_common_cols:
                headers = headers[:most_common_cols]

            # Process data rows
            data_rows = []
            for row in all_parsed_rows[1:]:
                if len(row) == most_common_cols:
                    data_rows.append(row)
                elif len(row) < most_common_cols:
                    padded_row = row + [""] * (most_common_cols - len(row))
                    data_rows.append(padded_row)
                elif len(row) > most_common_cols:
                    data_rows.append(row[:most_common_cols])

            return {
                "headers": headers,
                "rows": data_rows,
                "format": "structured",
                "delimiter": best_delimiter,
                "raw_text": table_text
            }

        return self._fallback_text_table(table_text)

    def _fallback_text_table(self, table_text: str) -> Dict[str, Any]:
        """Fallback for when structured parsing fails."""
        return {
            "raw_text": table_text,
            "format": "text",
            "headers": [],
            "rows": []
        }

    def _process_image_element(self, image_element: Image) -> Optional[Dict[str, Any]]:
        """Process an image element with deduplication."""
        try:
            image_data = {
                "type": "extracted_image",
                "format": "base64",
                "description": getattr(image_element, 'text', '') or f"Extracted image"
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
                # Generate hash for deduplication
                try:
                    if base64_data.startswith('data:image'):
                        hash_data = base64_data.split(',')[1]
                    else:
                        hash_data = base64_data

                    image_bytes = base64.b64decode(hash_data)
                    image_hash = hashlib.md5(image_bytes).hexdigest()
                except:
                    image_hash = hashlib.md5(base64_data.encode()).hexdigest()

                # Check for duplicates
                if image_hash in self.seen_image_hashes:
                    logger.info(f"Skipping duplicate image (hash: {image_hash[:8]})")
                    existing_image = self.seen_image_hashes[image_hash]
                    return {
                        "image_id": existing_image["image_id"],
                        "description": existing_image["description"] + " (duplicate)",
                        "page_number": image_data["page_number"],
                        "type": "duplicate_reference",
                        "has_base64": False,
                        "original_image_id": existing_image["image_id"]
                    }

                # New unique image
                self.image_counter += 1
                image_id = f"img_{self.image_counter}_{image_hash[:8]}"

                # Ensure proper data URL format
                if not base64_data.startswith('data:image'):
                    image_data["base64"] = f"data:image/png;base64,{base64_data}"
                else:
                    image_data["base64"] = base64_data

                image_data["image_id"] = image_id
                image_data["image_hash"] = image_hash

                # Store in seen images
                self.seen_image_hashes[image_hash] = image_data
                return image_data
            else:
                return None

        except Exception as e:
            logger.warning(f"Error processing image: {e}")
            return None

    def _create_table_summary(self, table_data: Dict) -> str:
        """Create intelligent table summary for any document type."""
        if not isinstance(table_data, dict):
            return "Table data"

        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])

        if headers and rows:
            # Clean headers and get meaningful ones
            clean_headers = [h.strip() for h in headers if h and str(h).strip()]

            if clean_headers:
                # Show first 2-3 meaningful headers
                header_preview = ', '.join(clean_headers[:2])
                if len(clean_headers) > 2:
                    header_preview += f" (+ {len(clean_headers) - 2} more)"

                return f"{len(headers)} columns × {len(rows)} rows: {header_preview}"
            else:
                return f"{len(headers)} columns × {len(rows)} rows"

        elif table_data.get("raw_text"):
            # Extract first meaningful line from raw text
            lines = table_data["raw_text"].split('\n')
            meaningful_lines = [line.strip() for line in lines if line.strip() and len(line.strip()) > 3]

            if meaningful_lines:
                first_line = meaningful_lines[0]
                # Clean up the line
                first_line = first_line.replace('|', ' ').replace('\t', ' ')
                first_line = ' '.join(first_line.split())  # Remove extra spaces

                # Truncate if too long
                if len(first_line) > 60:
                    first_line = first_line[:57] + "..."

                return first_line
            else:
                return "Table data"

        return "Table data"

    def _clean_text(self, text: str) -> str:
        """Clean text with unstructured cleaners and custom rules."""
        if not text:
            return ""

        # Apply unstructured cleaners
        text = clean_extra_whitespace(text)
        text = clean_non_ascii_chars(text)

        # Custom cleaning
        # Fix repeated single character headers
        text = re.sub(r'##\s+([A-Z])\s*\n(?=##\s+[A-Z])', r'\1', text)

        # Remove document metadata junk
        text = re.sub(r'WF\d+[A-Z]+-\d+[A-Z]+-\d+_[A-Z]+\.indd\s+\d+', '', text)
        text = re.sub(r'\d{4}-\d+-\d+\s+\d+:\d+:\d+', '', text)

        # Standard cleaning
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