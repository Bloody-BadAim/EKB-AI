import io
import os
import re
import datetime
import pdfplumber
import pandas as pd
from PIL import Image
from typing import List, Union
from io import BytesIO
import argostranslate.package
import argostranslate.translate
import base64
from IPython.display import Image, display

from io import BytesIO
from concurrent.futures import ProcessPoolExecutor
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict, Tuple, Optional, Union

try:
    from unstructured.documents.elements import Table
    print("Table is correct geïmporteerd!")
except ModuleNotFoundError as e:
    print(f"Fout bij importeren van Table: {e}")


from unstructured.partition.pdf import partition_pdf
from src.data_access.UploadedFileMimic import UploadedFileMimic


class DocumentProcessor:
    """Processes PDFs, extracts text, tables, and images."""

    def __init__(self, settings=None):
        self.default_settings = {
            "invalid table threshold % filled": 25,
            "replace nr of patterns in text": 4,
            "chunk size": 1024,
            "chunk overlap %": 20,
            "nr of workers": 1,
            "include TOC": False,
            "include tables": True,
            "include images": True,
        }
        # If custom settings are provided, update the default settings
        if settings is not None:
            self.settings = {**self.default_settings, **settings}
        else:
            self.settings = self.default_settings

    @staticmethod
    def translate_nl_to_en(text):
        """Translate Dutch text to English."""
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

    def process_pdf_text(self, pdf_file: UploadedFileMimic) -> Tuple[str, datetime.datetime]:
        """Process a PDF file and extract text and tables using Unstructured."""
        print(f"Processing PDF: {file_name}")
        with pdf_file as pdf_stream:
            # Extract text
            texts = self.extract_text_with_pdfplumber(pdf_stream)

            # Reset stream position
            pdf_stream.seek(0)

        # Process text content
        text_content = "\n".join([text[1] for text in texts])


        last_updated = getattr(pdf_file, 'last_updated', None)
        return pdf_file.name, last_updated

    def extract_chunks_with_unstructured(self, pdf_path: Union[str, BytesIO]):
        """Extract chunks from a PDF using Unstructured with advanced chunking strategy."""
        kwargs = {
            "chunking_strategy": "by_title",
            "extract_images": self.settings["include images"],
            "infer_table_structure": True,
            "strategy": "hi_res",
            "extract_image_block_types": ["Image"],
            "extract_image_block_to_payload": True,
            "max_characters": 10000,
            "combine_text_under_n_chars": 2000,
            "new_after_n_chars": 6000,
        }

        if isinstance(pdf_path, BytesIO):
            chunks = partition_pdf(file=pdf_path, **kwargs)
        else:
            chunks = partition_pdf(filename=pdf_path, **kwargs)

        return chunks

    def extract_tables_with_unstructured(self, chunks) -> List[str]:
        """Use Unstructured to extract tables from nested CompositeElements."""
        try:
            tables = []

            for chunk in chunks:
                # If the chunk itself is a Table
                if isinstance(chunk, Table):
                    html = getattr(chunk.metadata, "text_as_html", None)
                    if html:
                        tables.append(html)

                # If it's a CompositeElement, inspect its elements
                elif isinstance(chunk, CompositeElement):
                    for sub_element in getattr(chunk.metadata, "orig_elements", []):
                        if isinstance(sub_element, Table):
                            html = getattr(sub_element.metadata, "text_as_html", None)
                            if html:
                                tables.append(html)

            print(f"Extracted {len(tables)} tables as HTML from PDF")
            return tables

        except Exception as e:
            print(f"Error extracting tables with Unstructured: {e}")
            return []

    def separate_chunks(self ,chunks):
        """
        Separate chunks into texts, tables, and images with captions, even when using chunking.
        """
        texts, tables, images = [], [], []

        for el in chunks:
            elements = []
            if isinstance(el, CompositeElement):
                elements = getattr(el.metadata, "orig_elements", [])
            else:
                elements = [el]

            for sub_el in elements:
                if isinstance(sub_el, NarrativeText):
                    texts.append(sub_el)
                elif isinstance(sub_el, Table):
                    tables.append(sub_el)
                elif isinstance(sub_el, Image):
                    images.append(sub_el)

        return texts, tables, images

    def extract_images_with_unstructured(self, chunks) -> List[str]:
        """Extract images using Unstructured."""
        images = []
        try:
            for chunk in chunks:
                if isinstance(chunk, Image):
                    # Safely access metadata
                    metadata = getattr(chunk, 'metadata', {})
                    page_number = metadata.get('page_number', 'Unknown')
                    src = metadata.get('src', 'Unknown')

                    # Format image data
                    image_path = f"Image (Page {page_number}): {src}"
                    images.append(image_path)
        except Exception as e:
            print(f"Error extracting images: {e}")
        return images

    def format_unstructured_tables(self, tables: List[Table]) -> str:
        """Format Unstructured tables for inclusion in the document."""
        formatted_tables = []

        for i, table in enumerate(tables):
            # Convert the table to a string representation
            try:
                # Get table metadata
                table_number = i + 1
                table_page = getattr(table, 'metadata', {}).get('page_number', 'Unknown')

                # Format table header
                table_header = f"Table {table_number} (Page {table_page}):"

                # Get table content (assuming you have rows to iterate over)
                table_content = "<table border='1'>"
                for row in table.rows:
                    table_content += "<tr>"
                    for cell in row:
                        table_content += f"<td>{cell}</td>"
                    table_content += "</tr>"
                table_content += "</table>"

                # Add to formatted tables
                formatted_tables.append(f"{table_header}\n{table_content}")
            except Exception as e:
                print(f"Error formatting table {i}: {e}")
                continue

        return "\n\n".join(formatted_tables)

    def format_image(self, image: Image) -> str:
        """Format extracted image data (return image path or URL)."""
        image_path = f"Image (Page {image.metadata.get('page_number', '?')}): {image.metadata.get('src', 'Unknown')}"
        return image_path

    def extract_text_with_pdfplumber(self, pdf_path: Union[str, BytesIO], max_pages: Optional[int] = None) -> List[
        Tuple[int, str]]:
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
            print(f"Error extracting text with pdfplumber: {e}")

        return all_texts

    def extract_images_with_pdfplumber(self, pdf_path: Union[str, BytesIO], output_format: str = "PNG") -> List:
        """Temporarily disabled image extraction."""
        return []

    def process_pdf_images(self, pdf_file: UploadedFileMimic, output_format: str = "PNG") -> List:
        """Temporarily disabled image processing."""
        pass

    def create_chunks_from_text(self, text: str, file_name: str, last_updated: datetime.datetime) -> List[str]:
        """Split text into chunks for vectorization."""
        chunk_overlap = int(self.settings["chunk size"] * (self.settings["chunk overlap %"] / 100))
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "],
            chunk_size=self.settings["chunk size"],
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False
        )
        chunks = text_splitter.split_text(text)
        updated_chunks = []

        for chunk in chunks:
            updated_chunk = f"File: {file_name}\nLast Updated: {last_updated}\n{chunk}"
            updated_chunks.append(updated_chunk)

        return updated_chunks

    def remove_patterns(self, text: str, nr_patterns: int = 4) -> str:
        """Remove unnecessary patterns from text."""
        if not text:
            return ''
        text = re.sub(r'\(cid:\d+\)', '', text)
        text = re.sub(fr'[.\s]{{{nr_patterns},}}', '...', text)
        return text.strip()

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """Process PDF and extract text and tables."""
        try:
            with io.BytesIO(pdf_file.read()) as pdf_stream:
                # Extract text and tables
                chunks = self.extract_chunks_with_unstructured(pdf_stream)

                # Reset stream position for further processing
                pdf_stream.seek(0)

                # Extract text with pdfplumber
                texts = self.extract_text_with_pdfplumber(pdf_stream)
                text_content = "\n".join([text[1] for text in texts])

                # Extract tables from chunks
                tables = self.extract_tables_with_unstructured(chunks)

                # Get metadata
                last_updated = getattr(pdf_file, 'last_updated', None)

                return {
                    "name": pdf_file.name,
                    "last_updated": last_updated,
                    "text": text_content,
                    "tables": tables
                }
        except Exception as e:
            print(f"Error processing PDF {pdf_file.name}: {e}")
            return {"name": pdf_file.name, "text": "", "tables": []}

    def process_multiple_pdfs(self, pdf_files: List[UploadedFileMimic]) -> List[Dict[str, Union[str, List[str]]]]:
        """Process multiple PDFs concurrently."""
        with ProcessPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
            results = list(executor.map(self.process_pdf, pdf_files))
        return results
