import io
import re
import datetime
import pdfplumber
import pandas as pd
from PIL import Image as PILImage
import base64
from typing import List, Union
from io import BytesIO
import argostranslate.package
import argostranslate.translate
from unstructured.documents.elements import Table, CompositeElement, NarrativeText
from unstructured.documents.elements import Image as DocImage
from IPython.display import display, Image as IPyImage
from langchain.schema import Document

from concurrent.futures import ProcessPoolExecutor
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict, Tuple, Optional, Union

from unstructured.partition.pdf import partition_pdf
from src.data_access.UploadedFileMimic import UploadedFileMimic

import logging
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Processes PDFs, extracts text, tables, and images."""

    def __init__(self, settings=None):
        try:
            self.default_settings = {
                "invalid table threshold % filled": 25,
                "replace nr of patterns in text": 4,
                "chunk size": 1024,
                "chunk overlap %": 20,
                "nr of workers": 1,
                "include TOC": False,
                "include tables": False,
                "include images": True,
            }
            if settings is not None:
                self.settings = {**self.default_settings, **settings}
            else:
                self.settings = self.default_settings
        except Exception as e:
            logger.exception("Exception in DocumentProcessor.__init__")

    @staticmethod
    def translate_nl_to_en(text):
        """Translate Dutch text to English."""
        try:
            available_languages = [lang.code for lang in argostranslate.translate.get_installed_languages()]
            if "nl" not in available_languages or "en" not in available_languages:
                print("Dutch-to-English translation model is missing! Installing now...")
                argostranslate.package.update_package_index()
                available_packages = argostranslate.package.get_available_packages()

                package_to_install = next(
                    (p for p in available_packages if p.from_code == "nl" and p.to_code == "en"), None
                )

                if package_to_install:
                    argostranslate.package.install_from_path(package_to_install.download())
                    print("Translation model installed successfully.")
                else:
                    print("Translation package not found.")
                    return "Translation unavailable"

            return argostranslate.translate.translate(text, "nl", "en")
        except Exception as e:
            logger.exception("Exception in translate_nl_to_en")
            return "Translation unavailable"

    def process_pdf_text(self, pdf_file: BytesIO, file_name: str) -> Tuple[str, datetime.datetime, str, List[Table]]:
        """Process a PDF file and extract text and tables using Unstructured."""
        try:
            print(f"Processing PDF: {file_name}")
            with pdf_file as pdf_stream:
                # Extract text
                texts = self.extract_text_with_pdfplumber(pdf_stream)

                # Reset stream position
                pdf_stream.seek(0)

                # Extract tables only if the setting is enabled
                tables = []
                if self.settings["include tables"]:
                    tables = self.extract_tables_with_unstructured(pdf_stream)

            # Process text content
            text_content = "\n".join([text[1] for text in texts])

            # Process table content
            table_content = ""
            if tables and self.settings["include tables"]:
                table_content = self.format_unstructured_tables(tables)

            return file_name, datetime.datetime.now(), texts, tables
        except Exception as e:
            logger.exception("Exception in process_pdf_text")
            return file_name, datetime.datetime.now(), [], []

    def extract_tables_with_unstructured(self, pdf_path: Union[str, BytesIO]) -> List[Table]:
        """Use Unstructured to extract tables from a PDF."""
        try:
            if isinstance(pdf_path, BytesIO):
                chunks = partition_pdf(
                    file=pdf_path,
                    extract_images=self.settings["include images"],
                    infer_table_structure=True,
                    strategy="hi_res",
                )
            else:
                chunks = partition_pdf(
                    filename=pdf_path,
                    extract_images=self.settings["include images"],
                    infer_table_structure=True,
                    strategy="hi_res",
                )

            # Extract only table elements
            tables = [chunk for chunk in chunks if isinstance(chunk, Table)]
            print(f"Extracted {len(tables)} tables from PDF")
            return tables
        except Exception as e:
            logger.exception("Exception in extract_tables_with_unstructured")
            return []

    def format_unstructured_tables(self, tables: List[Table]) -> str:
        """Format Unstructured tables for inclusion in the document."""
        formatted_tables = []

        for i, table in enumerate(tables):
            try:
                table_number = i + 1
                table_page = getattr(table, 'metadata', {}).get('page_number', 'Unknown')
                table_header = f"Table {table_number} (Page {table_page}):"
                table_content = str(table)
                formatted_tables.append(f"{table_header}\n{table_content}")
            except Exception as e:
                logger.warning(f"Error formatting table {i}: {e}")
                continue

        return "\n\n".join(formatted_tables)

    def extract_text_with_pdfplumber(self, pdf_path: Union[str, BytesIO], max_pages: Optional[int] = None) -> List[Tuple[int, str]]:
        """Extract text from a PDF using pdfplumber."""
        all_texts = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)

                if max_pages is None or max_pages > total_pages:
                    max_pages = total_pages

                for page_number in range(max_pages):
                    page = pdf.pages[page_number]
                    text = page.extract_text() or ""
                    all_texts.append((page_number + 1, text))
        except Exception as e:
            logger.exception("Exception in extract_text_with_pdfplumber")
        return all_texts

    def create_chunks_from_text(self, texts: List[Tuple[int, str]], file_name: str, last_updated: datetime.datetime) -> List[Document]:
        """
        Maak één chunk per pagina, met correcte page_number en file_name in metadata.
        texts: lijst van (page_number, text) tuples, zoals uit extract_text_with_pdfplumber.
        """
        chunks = []
        try:
            for page_number, text in texts:
                if text.strip():
                    chunk_content = f"File: {file_name}\nLast Updated: {last_updated}\n{text}"
                    chunks.append(
                        Document(
                            page_content=chunk_content,
                            metadata={
                                "page_number": page_number,
                                "file_name": file_name
                            }
                        )
                    )
        except Exception as e:
            logger.exception("Exception in create_chunks_from_text")
        return chunks

    def remove_patterns(self, text: str, nr_patterns: int = 4) -> str:
        """Remove unnecessary patterns from text."""
        try:
            if not text:
                return ''
            text = re.sub(r'\(cid:\d+\)', '', text)
            text = re.sub(fr'[.\s]{{{nr_patterns},}}', '...', text)
            return text.strip()
        except Exception as e:
            logger.warning(f"Exception in remove_patterns: {e}")
            return text if text else ''

    def combine_text_and_tables(self, tables: List[Table], texts: List[str], include_tables: bool = True) -> str:
        """
        Combines the extracted tables and text content into a single document.
        """
        try:
            combined_content = "\n".join(texts)
            if include_tables and tables:
                for table in tables:
                    combined_content += f"\n\nTable:\n{table}"
            return combined_content
        except Exception as e:
            logger.warning(f"Exception in combine_text_and_tables: {e}")
            return "\n".join(texts)

    def process_pdf(self, pdf_file: UploadedFileMimic, file_name: str) -> Tuple[List[str], List[Table]]:
        """
        Process a PDF file and prepare chunks and raw tables.
        """
        print(f"Processing PDF: {file_name}")

        try:
            file_name, last_updated, texts, tables = self.process_pdf_text(pdf_file, file_name)
        except Exception as e:
            logger.exception("Exception in process_pdf_text (process_pdf)")
            return [], []

        try:
            chunks = self.create_chunks_from_text(texts, file_name, last_updated)
            print(f"Created {len(chunks)} chunks for vectorization")
        except Exception as e:
            logger.exception("Exception in create_chunks_from_text (process_pdf)")
            chunks = []

        return chunks, tables

    def process_multiple_pdfs(self, pdf_files: List[UploadedFileMimic]) -> Tuple[List[str], List[Table]]:
        """Process multiple PDF files and return combined chunks and tables."""
        all_chunks = []
        all_tables = []
        try:
            for pdf_file in pdf_files:
                chunks, tables = self.process_pdf(pdf_file, pdf_file.name)
                all_chunks.extend(chunks)
                all_tables.extend(tables)
        except Exception as e:
            logger.exception("Exception in process_multiple_pdfs")
        return all_chunks, all_tables

    def extract_images(self, pdf_path: Union[str, BytesIO], file_name: str = None) -> List[DocImage]:
        images = []
        try:
            if isinstance(pdf_path, BytesIO):
                chunks = partition_pdf(
                    file=pdf_path,
                    extract_images=True,
                    extract_image_block_types=["Image"],
                    extract_image_block_to_payload=True,
                    strategy="hi_res",
                )
            else:
                chunks = partition_pdf(
                    filename=pdf_path,
                    extract_images=True,
                    extract_image_block_types=["Image"],
                    extract_image_block_to_payload=True,
                    strategy="hi_res",
                )

            for el in chunks:
                if isinstance(el, DocImage):
                    image_base64 = getattr(el.metadata, "image_base64", "")
                    if image_base64:
                        try:
                            image_data = base64.b64decode(image_base64.split(",")[-1])
                            with BytesIO(image_data) as img_io:
                                with PILImage.open(img_io) as pil_img:
                                    width, height = pil_img.size
                                    if width < 150 or height < 150:
                                        continue
                        except Exception as e:
                            logger.warning(f"Exception checking image size: {e}")
                            continue
                    if file_name:
                        setattr(el.metadata, "file_name", file_name)
                    if not hasattr(el.metadata, "page_number") or getattr(el.metadata, "page_number", None) is None:
                        page_number = getattr(el, "page_number", None) or getattr(el.metadata, "page_number", None)
                        if page_number is not None:
                            setattr(el.metadata, "page_number", page_number)
                    images.append(el)
                elif isinstance(el, CompositeElement):
                    nested_elements = getattr(el.metadata, "orig_elements", [])
                    for sub_el in nested_elements:
                        if isinstance(sub_el, DocImage):
                            if file_name:
                                setattr(sub_el.metadata, "file_name", file_name)
                            if not hasattr(sub_el.metadata, "page_number") or getattr(sub_el.metadata, "page_number", None) is None:
                                page_number = getattr(sub_el, "page_number", None) or getattr(sub_el.metadata, "page_number", None)
                                if page_number is not None:
                                    setattr(sub_el.metadata, "page_number", page_number)
                            images.append(sub_el)
            return images

        except Exception as e:
            logger.exception("Exception in extract_images")
            return []
