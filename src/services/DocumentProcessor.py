import io
import os
import re
import datetime
import pdfplumber
import pandas as pd
from PIL import Image
from PIL import Image as PILImage
from typing import List, Union
from io import BytesIO
import argostranslate.package
import argostranslate.translate
import base64
from IPython.display import Image, display
from unstructured.documents.elements import Table

from io import BytesIO
from concurrent.futures import ProcessPoolExecutor
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict, Tuple, Optional, Union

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
            "include tables": False,
            "include images": True,
        }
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

    def process_pdf_text(self, pdf_file: BytesIO, file_name: str) -> Tuple[str, datetime.datetime, str, List[Table]]:
        """Process a PDF file and extract text and tables using Unstructured."""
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

        return file_name, datetime.datetime.now(), text_content, tables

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
            print(f"Error extracting tables with Unstructured: {e}")
            return []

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

                # Get table content
                table_content = str(table)

                # Add to formatted tables
                formatted_tables.append(f"{table_header}\n{table_content}")
            except Exception as e:
                print(f"Error formatting table {i}: {e}")
                continue

        return "\n\n".join(formatted_tables)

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

    def extract_images_with_unstructured(self, pdf_path: Union[str, BytesIO]) -> List[dict]:
        """
        Extract images from a PDF file using the Unstructured library.
        Returns a list of dictionaries containing image data and metadata.
        """
        try:
            chunks = partition_pdf(
                filename=pdf_path if isinstance(pdf_path, str) else None,
                file=pdf_path if isinstance(pdf_path, BytesIO) else None,
                extract_images=True,
                infer_table_structure=False,
                strategy="hi_res",
            )

            images = []
            for chunk in chunks:
                if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "image"):
                    image_data = chunk.metadata.image
                    images.append({
                        "image_data": image_data,
                        "metadata": chunk.metadata
                    })

            print(f"Extracted {len(images)} images from PDF.")
            return images
        except Exception as e:
            print(f"Error extracting images with Unstructured: {e}")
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

    def combine_text_and_tables(self, tables: List[Table], texts: List[str], include_tables: bool = True) -> str:
        """
        Combines the extracted tables and text content into a single document.

        Args:
            tables (List[Table]): A list of extracted tables from the PDF.
            texts (List[str]): A list of extracted text content from the PDF.
            include_tables (bool, optional): Whether to include tables in the combined document. Default is True.

        Returns:
            str: The combined text and table content as a single document.
        """
        combined_content = "\n".join(texts)
        if include_tables and tables:
            for table in tables:
                combined_content += f"\n\nTable:\n{table}"
        return combined_content

    def process_pdf(self, pdf_file: UploadedFileMimic, file_name: str) -> Tuple[List[str], List[Table]]:
        """
        Process a PDF file and prepare chunks and raw tables.

        Args:
            pdf_file (UploadedFileMimic): The PDF file to process.
            file_name (str): The name of the PDF file.

        Returns:
            Tuple[List[str], List[Table]]: A tuple containing text chunks and extracted tables.
        """
        print(f"Processing PDF: {file_name}")

        # Step 1: Extract text and tables
        try:
            file_name, last_updated, combined_text, tables = self.process_pdf_text(pdf_file, file_name)
        except Exception as e:
            print(f"Error processing PDF text: {e}")
            return [], []

        # Step 2: Create chunks from the combined text
        try:
            chunks = self.create_chunks_from_text(combined_text, file_name, last_updated)
            print(f"Created {len(chunks)} chunks for vectorization")
        except Exception as e:
            print(f"Error creating chunks: {e}")
            chunks = []

        # Step 3: Return the processed chunks and tables
        return chunks, tables

    def process_multiple_pdfs(self, pdf_files: List[UploadedFileMimic]) -> Tuple[List[str], List[Table]]:
        """Process multiple PDF files and return combined chunks and tables."""
        all_chunks = []
        all_tables = []

        for pdf_file in pdf_files:
            chunks, tables = self.process_pdf(pdf_file, pdf_file.name)
            all_chunks.extend(chunks)
            all_tables.extend(tables)

        return all_chunks, all_tables

    @staticmethod
    def process_images_with_context(chunks, context=2):
        """
        Verwerkt afbeeldingen uit chunks en toont ze samen met hun context.

        Args:
            chunks (list): De lijst van chunks die afbeeldingen en andere elementen bevatten.
            context (int): Het aantal contextuele elementen dat vóór en na de afbeelding wordt getoond.
        """
        for chunk_idx, chunk in enumerate(chunks):
            orig_elements = getattr(chunk.metadata, "orig_elements", [])
            for orig_idx, el in enumerate(orig_elements):
                if isinstance(el, DocImage):
                    print(f"\n--- Image at chunk {chunk_idx}, orig_element {orig_idx} ---")

                    # Toon context vóór de afbeelding
                    print("\nContext BEFORE:")
                    for i in range(max(0, orig_idx - context), orig_idx):
                        context_el = orig_elements[i]
                        print(f"[{i}] {context_el.__class__.__name__}: {getattr(context_el, 'text', '').strip()}")

                    # Decodeer en toon de afbeelding
                    b64 = el.metadata.get("image_base64", "")
                    if b64.startswith("data:image"):
                        b64 = b64.split(",")[1]
                    try:
                        display(Image(data=base64.b64decode(b64)))
                    except Exception as e:
                        print("❌ Error displaying image:", e)

                    # Toon context na de afbeelding
                    print("\nContext AFTER:")
                    for i in range(orig_idx + 1, min(len(orig_elements), orig_idx + context + 1)):
                        context_el = orig_elements[i]
                        print(f"[{i}] {context_el.__class__.__name__}: {getattr(context_el, 'text', '').strip()}")


# Example usage
processor = DocumentProcessor()
pdf_file = UploadedFileMimic(name="example.pdf", content=b"...")  # Replace with actual file content
extracted_images = processor.extract_images_with_pdfplumber(pdf_file)

if extracted_images:
    for i, image in enumerate(extracted_images):
        image.save(f"extracted_image_{i + 1}.png")
else:
    print("No images extracted.")
