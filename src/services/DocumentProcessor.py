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

# Unstructured imports
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Table, Image, Title, Header, NarrativeText
from unstructured.cleaners.core import clean_extra_whitespace, clean_non_ascii_chars

# Optional imports
try:
    from langdetect import detect

    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    import argostranslate.translate

    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False

from src.data_access.UploadedFileMimic import UploadedFileMimic

# Suppress warnings
warnings.filterwarnings("ignore", message="CropBox missing")
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """High-performance document processor for Dutch/English user manuals."""

    def __init__(self, settings=None):
        defaults = {
            "chunk_size": 1024,
            "chunk_overlap": 200,
            "nr_of_workers": 4,
            "include_tables": True,
            "include_images": True,
            "include_headers": True,
            "auto_detect_language": True,
            "clean_text": True,
            "quality_threshold": 0.7,
        }

        self.settings = {**defaults, **(settings or {})}

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings["chunk_size"],
            chunk_overlap=self.settings["chunk_overlap"],
            separators=["\n\n\n", "\n\n", "\n# ", "\n## ", "\n", ". ", "! ", "? ", " ", ""]
        )

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """Process PDF with intelligent strategy selection and robust error handling."""
        logger.info(f"Processing: {pdf_file.name}")

        metadata = {
            "filename": pdf_file.name,
            "filesize": len(pdf_file.read()),
            "processed_date": datetime.datetime.now().isoformat(),
        }

        pdf_file.seek(0)

        try:
            # Validate PDF file first
            pdf_content = pdf_file.read()
            if len(pdf_content) < 100:
                raise ValueError(f"PDF file {pdf_file.name} is too small or empty")

            # Check if it's a valid PDF
            if not pdf_content.startswith(b'%PDF'):
                raise ValueError(f"File {pdf_file.name} does not appear to be a valid PDF")

            with BytesIO(pdf_content) as pdf_stream:
                # Try fast strategy first
                strategy = "fast"
                metadata["strategy_used"] = strategy

                try:
                    # Extract content with fast strategy
                    elements = self._extract_content(pdf_stream, strategy)

                    # If we get very little content, try hi_res
                    text_content = " ".join(getattr(el, 'text', '') for el in elements)
                    if len(text_content.strip()) < 50:
                        logger.info(f"Fast strategy yielded little content for {pdf_file.name}, trying hi_res")
                        strategy = "hi_res"
                        metadata["strategy_used"] = strategy
                        elements = self._extract_content(pdf_stream, strategy)

                except Exception as e:
                    logger.warning(f"Strategy {strategy} failed for {pdf_file.name}: {e}")
                    # Try the other strategy
                    try:
                        strategy = "fast" if strategy == "hi_res" else "hi_res"
                        metadata["strategy_used"] = f"fallback_{strategy}"
                        elements = self._extract_content(pdf_stream, strategy)
                    except Exception as e2:
                        logger.error(f"Both strategies failed for {pdf_file.name}: {e2}")
                        # Return minimal result to avoid complete failure
                        return {
                            "text": f"Could not extract content from {pdf_file.name}. File may be corrupted or protected.",
                            "metadata": metadata,
                            "tables": [],
                            "images": []
                        }

                # Process elements
                processed = self._process_elements(elements)

                # Detect language
                language = self._detect_language(processed["text"])
                metadata["detected_language"] = language

                # Apply language-specific cleaning
                if language in ["nl", "en"]:
                    processed["text"] = self._clean_text_language_specific(processed["text"], language)

                # Combine all content
                final_text = self._combine_content(processed)

                if len(final_text.strip()) < 50:
                    logger.warning(f"Very little content extracted from {pdf_file.name}")
                    final_text = f"Minimal content extracted from {pdf_file.name}. File may be image-based or protected."

                logger.info(f"✓ Processed {pdf_file.name}: {len(final_text)} chars, language: {language}")

                return {
                    "text": final_text,
                    "metadata": metadata,
                    "tables": processed.get("tables", []),
                    "images": processed.get("images", [])
                }

        except Exception as e:
            logger.error(f"Error processing {pdf_file.name}: {e}")
            return {
                "text": f"Error processing {pdf_file.name}: {str(e)}",
                "metadata": metadata,
                "tables": [],
                "images": []
            }

    def _determine_strategy(self, pdf_stream: BytesIO) -> str:
        """Determine optimal processing strategy."""
        pdf_stream.seek(0)

        try:
            # Quick test extraction
            test_elements = partition_pdf(
                file=pdf_stream,
                strategy="fast",
                max_characters=1000,
                include_page_breaks=False
            )

            text_content = " ".join(getattr(el, 'text', '') for el in test_elements)

            # Decide strategy based on text density
            if len(text_content.strip()) < 100:
                return "hi_res"  # Likely scanned
            elif len(text_content) / max(len(test_elements), 1) < 50:
                return "hi_res"  # Low text density
            else:
                return "fast"  # Digital PDF

        except:
            return "fast"  # Fallback

    def _extract_content(self, pdf_stream: BytesIO, strategy: str) -> List[Any]:
        """Extract content using specified strategy with better error handling."""
        pdf_stream.seek(0)

        base_params = {
            "extract_images": self.settings["include_images"],
            "infer_table_structure": self.settings["include_tables"],
            "include_page_breaks": True,
            "extract_image_block_types": ["Image", "Table"],
            "extract_image_block_to_payload": False,  # Avoid payload issues
        }

        if strategy == "hi_res":
            strategy_params = {
                "strategy": "hi_res",
                "hi_res_model_name": "yolox",
                "chunking_strategy": "by_title",
                "max_characters": 2000,  # Smaller chunks for better structure
                "new_after_n_chars": 1800,
                "combine_text_under_n_chars": 100,
                "multipage_sections": True,  # Better handling of sections
            }
        else:
            strategy_params = {
                "strategy": "fast",
                "max_characters": 2000,  # Smaller chunks
                "new_after_n_chars": 1800,
                "combine_text_under_n_chars": 200,
                "multipage_sections": True,
            }

        try:
            elements = partition_pdf(file=pdf_stream, **{**base_params, **strategy_params})
            if not elements:
                raise ValueError("No elements extracted from PDF")
            return elements
        except Exception as e:
            # If the specified strategy fails, try minimal extraction
            logger.warning(f"Strategy {strategy} failed: {e}")
            try:
                pdf_stream.seek(0)
                # Minimal extraction with basic parameters
                elements = partition_pdf(
                    file=pdf_stream,
                    strategy="fast",
                    extract_images=False,
                    infer_table_structure=False,
                    max_characters=1000,
                    combine_text_under_n_chars=50
                )
                if not elements:
                    raise ValueError("Minimal extraction also failed")
                return elements
            except Exception as e2:
                logger.error(f"All extraction methods failed: {e2}")
                raise

    def _process_elements(self, elements: List[Any]) -> Dict[str, Any]:
        """Process extracted elements into structured content with better organization."""
        content = {"text_elements": [], "tables": [], "images": [], "headers": [], "figures": []}

        current_section = ""
        page_number = 1

        for element in elements:
            if not hasattr(element, 'text'):
                continue

            element_text = element.text.strip() if element.text else ""
            if not element_text:
                continue

            # Clean text
            if self.settings["clean_text"]:
                element_text = self._clean_text(element_text)

            # Categorize elements with better logic
            element_type = type(element).__name__

            if isinstance(element, (Title, Header)):
                if self.settings["include_headers"] and len(element_text) > 2:
                    # Clean header text
                    clean_header = re.sub(r'^#+\s*', '', element_text)  # Remove markdown headers
                    clean_header = re.sub(r'^\d+\.?\s*', '', clean_header)  # Remove numbering
                    if len(clean_header.strip()) > 2:
                        content["headers"].append(clean_header.strip())
                        current_section = clean_header.strip()

            elif isinstance(element, Table) and self.settings["include_tables"]:
                table_content = self._format_table_enhanced(element, current_section)
                if table_content and len(table_content.strip()) > 10:
                    content["tables"].append(table_content)

            elif isinstance(element, Image) and self.settings["include_images"]:
                image_content = self._format_image_enhanced(element, current_section)
                if image_content:
                    content["images"].append(image_content)

            else:
                # Regular text - check for table/figure references
                if self._is_table_reference(element_text):
                    enhanced_text = self._enhance_table_reference(element_text, current_section)
                    content["tables"].append(enhanced_text)
                elif self._is_figure_reference(element_text):
                    enhanced_text = self._enhance_figure_reference(element_text, current_section)
                    content["figures"].append(enhanced_text)
                elif len(element_text) > 10:  # Skip very short fragments
                    content["text_elements"].append({
                        "text": element_text,
                        "section": current_section,
                        "type": element_type
                    })

        # Combine all content with better structure
        all_text = []

        # Add headers and text in order
        current_section = ""
        for text_elem in content["text_elements"]:
            if text_elem["section"] != current_section and text_elem["section"]:
                all_text.append(f"\n## {text_elem['section']}\n")
                current_section = text_elem["section"]
            all_text.append(text_elem["text"])

        content["text"] = "\n".join(all_text)
        return content

    def _clean_text(self, text: str) -> str:
        """Clean text with unstructured cleaners and custom rules."""
        if not text:
            return ""

        # Apply unstructured cleaners
        text = clean_extra_whitespace(text)
        text = clean_non_ascii_chars(text)

        # Custom cleaning
        text = re.sub(r'[|]{2,}', ' ', text)  # Multiple pipes
        text = re.sub(r'[-]{3,}', '---', text)  # Multiple dashes
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Limit newlines

        return text.strip()

    def _clean_text_language_specific(self, text: str, language: str) -> str:
        """Apply language-specific text cleaning."""
        if language == "nl":
            # Dutch-specific OCR fixes
            replacements = {
                r'\bO(\d)': r'0\1',  # O instead of 0
                r'(\d)O\b': r'\g<1>0',
                r'\bl(\d)': r'1\1',  # l instead of 1
                r'rn\b': 'm',  # rn instead of m
            }
        elif language == "en":
            # English-specific OCR fixes
            replacements = {
                r'\bO(\d)': r'0\1',
                r'(\d)O\b': r'\g<1>0',
                r'\bl(\d)': r'1\1',
                r'rn\b': 'm',
            }
        else:
            return text

        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text)

        return text

    def _detect_language(self, text: str) -> str:
        """Detect document language."""
        if not self.settings["auto_detect_language"] or not text:
            return "unknown"

        # Use langdetect if available
        if LANGDETECT_AVAILABLE:
            try:
                detected = detect(text[:1000])
                return detected if detected in ['nl', 'en'] else "unknown"
            except:
                pass

        # Fallback: word-based detection
        dutch_words = {"het", "de", "een", "van", "is", "en", "voor", "met", "gebruiken", "installeren"}
        english_words = {"the", "of", "and", "to", "in", "is", "use", "install", "setup", "configure"}

        words = set(text.lower().split()[:100])  # First 100 words
        dutch_score = len(words & dutch_words)
        english_score = len(words & english_words)

        if dutch_score > english_score and dutch_score > 3:
            return "nl"
        elif english_score > dutch_score and english_score > 3:
            return "en"
        else:
            return "unknown"

    def _is_table_reference(self, text: str) -> bool:
        """Check if text contains table references."""
        table_patterns = [
            r'Table\s+\d+', r'TABLE\s+\d+', r'table\s+\d+',
            r'Tabel\s+\d+', r'tabel\s+\d+',
            r'results.*table', r'shown.*table', r'presented.*table'
        ]
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in table_patterns)

    def _is_figure_reference(self, text: str) -> bool:
        """Check if text contains figure references."""
        figure_patterns = [
            r'Figure\s+\d+', r'FIGURE\s+\d+', r'figure\s+\d+',
            r'Fig\.\s*\d+', r'fig\.\s*\d+',
            r'Afbeelding\s+\d+', r'afbeelding\s+\d+'
        ]
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in figure_patterns)

    def _enhance_table_reference(self, text: str, section: str) -> str:
        """Enhance text that references tables."""
        enhanced = f"\n### 📊 Tabel Referentie"
        if section:
            enhanced += f" ({section})"
        enhanced += f":\n{text}\n"
        return enhanced

    def _enhance_figure_reference(self, text: str, section: str) -> str:
        """Enhance text that references figures."""
        enhanced = f"\n### 🖼️ Afbeelding Referentie"
        if section:
            enhanced += f" ({section})"
        enhanced += f":\n{text}\n"
        return enhanced

    def _format_table_enhanced(self, table: Table, section: str = "") -> str:
        """Enhanced table formatting with better structure."""
        if not hasattr(table, 'text') or not table.text:
            return ""

        try:
            table_header = f"\n### 📊 Tabel"
            if section:
                table_header += f" ({section})"
            table_header += ":\n"

            # Try to parse HTML table if available
            if hasattr(table.metadata, 'text_as_html') and table.metadata.text_as_html:
                try:
                    structured_table = self._parse_html_table_enhanced(table.metadata.text_as_html)
                    if structured_table:
                        return table_header + structured_table + "\n"
                except:
                    pass

            # Fallback to text parsing with better formatting
            table_text = table.text.strip()

            # Try to detect and format table structure
            lines = [line.strip() for line in table_text.split('\n') if line.strip()]

            if len(lines) >= 2:
                # Try to detect delimiters and format as table
                formatted_table = self._format_table_lines(lines)
                return table_header + formatted_table + "\n"
            else:
                return table_header + table_text + "\n"

        except Exception as e:
            logger.warning(f"Error formatting table: {e}")
            return f"\n### 📊 Tabel:\n{table.text}\n"

    def _format_image_enhanced(self, image: Image, section: str = "") -> str:
        """Enhanced image formatting with better context."""
        image_header = f"\n### 🖼️ Afbeelding"
        if section:
            image_header += f" ({section})"
        image_header += ":\n"

        description = getattr(image, 'text', '').strip()
        if description and len(description) > 3:
            return image_header + description + "\n"
        else:
            return image_header + "Een afbeelding is beschikbaar op deze locatie in het document.\n"

    def _parse_html_table_enhanced(self, html_content: str) -> str:
        """Enhanced HTML table parsing with better formatting."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')

            table = soup.find('table')
            if not table:
                return ""

            rows = []
            headers = []

            # Extract headers
            header_row = table.find('tr')
            if header_row:
                headers = [th.get_text(strip=True) for th in header_row.find_all(['th', 'td'])]
                if headers and any(headers):
                    rows.append(" | ".join(headers))
                    rows.append("|".join(["---"] * len(headers)))

            # Extract data rows
            data_rows = table.find_all('tr')[1:] if headers else table.find_all('tr')
            for row in data_rows:
                cells = [td.get_text(strip=True) for td in row.find_all(['td', 'th'])]
                if cells and any(cells):
                    rows.append(" | ".join(cells))

            return "\n".join(rows) if rows else ""

        except Exception as e:
            logger.warning(f"Error parsing HTML table: {e}")
            return html_content

    def _format_table_lines(self, lines: List[str]) -> str:
        """Format text lines as a table structure."""
        # Try different delimiters
        delimiters = ['\t', '|', ',', ';', '  ']  # Added double space

        best_delimiter = None
        max_consistent_cols = 0

        for delimiter in delimiters:
            col_counts = [len(line.split(delimiter)) for line in lines]
            if len(set(col_counts)) <= 2 and max(col_counts) > max_consistent_cols:  # Allow some variation
                max_consistent_cols = max(col_counts)
                best_delimiter = delimiter

        if best_delimiter and max_consistent_cols > 1:
            formatted_rows = []
            for i, line in enumerate(lines):
                cells = [cell.strip() for cell in line.split(best_delimiter)]
                if len(cells) >= 2:  # At least 2 columns
                    formatted_rows.append(" | ".join(cells))
                    # Add separator after header (first row)
                    if i == 0 and len(cells) > 1:
                        formatted_rows.append("|".join(["---"] * len(cells)))

            return "\n".join(formatted_rows)
        else:
            # Return as formatted text if no clear table structure
            return "\n".join(f"  {line}" for line in lines)

    def _combine_content(self, processed: Dict[str, Any]) -> str:
        """Combine all processed content with enhanced structure."""
        content_parts = []

        # Add main text first
        if processed.get("text"):
            content_parts.append(processed["text"])

        # Add tables with clear separation
        if self.settings["include_tables"] and processed.get("tables"):
            content_parts.extend(processed["tables"])

        # Add figure references
        if processed.get("figures"):
            content_parts.extend(processed["figures"])

        # Add images
        if self.settings["include_images"] and processed.get("images"):
            content_parts.extend(processed["images"])

        # Join with proper spacing and clean up
        combined = "\n\n".join(filter(None, content_parts))

        # Clean up excessive whitespace
        combined = re.sub(r'\n{3,}', '\n\n', combined)
        combined = re.sub(r'[ \t]+', ' ', combined)  # Normalize spaces

        return combined.strip()