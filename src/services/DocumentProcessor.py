#!/usr/bin/env python3
import re
import datetime
import warnings
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any

from unstructured.documents.elements import (
    Element, CompositeElement, NarrativeText, Table, Image
)
from unstructured.partition.pdf import partition_pdf
from src.data_access.UploadedFileMimic import UploadedFileMimic

warnings.filterwarnings("ignore", message="CropBox missing from /Page, defaulting to MediaBox")
warnings.filterwarnings("ignore", category=UserWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*")

class DocumentProcessor:
    """Processes PDF documents to extract text, tables, and images."""

    def __init__(self, settings=None):
        self.default_settings = {
            "chunk_size": 1024,
            "chunk_overlap": 200,
            "nr_of_workers": 4,
            "include_tables": True,
            "include_images": True,
        }
        
        if settings is not None:
            self.settings = {**self.default_settings, **settings}
        else:
            self.settings = self.default_settings

    @staticmethod
    def translate_nl_to_en(text):
        """Translate Dutch text to English."""
        try:
            import argostranslate.package
            import argostranslate.translate
            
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
        except ImportError:
            print("Argostranslate not available. Returning original text.")
            return text

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """Process a PDF file and extract text, tables, and images."""
        file_metadata = {
            "filename": pdf_file.name,
            "filesize": len(pdf_file.read()),
            "processed_date": datetime.datetime.now().isoformat(),
        }
        
        pdf_file.seek(0)
        
        try:
            print(f"Processing PDF: {pdf_file.name}")
            with BytesIO(pdf_file.read()) as pdf_stream:
                chunks = self._extract_chunks(pdf_stream)
                texts, tables, images = self._separate_chunks(chunks)
                
                text_content = "\n".join([text.text for text in texts])
                print(f"✓ Extracted {len(text_content)} characters of text")
                
                table_content = ""
                if self.settings["include_tables"] and tables:
                    try:
                        table_content = self._format_tables(tables)
                        print(f"✓ Extracted {len(tables)} tables")
                    except Exception as e:
                        print(f"Warning: Error processing tables: {e}")
                
                image_content = ""
                if self.settings["include_images"] and images:
                    try:
                        image_content = self._format_images(images)
                        print(f"✓ Extracted {len(images)} images")
                    except Exception as e:
                        print(f"Warning: Error processing images: {e}")
                
                all_content = text_content
                if table_content:
                    all_content += f"\n\n{table_content}"
                if image_content:
                    all_content += f"\n\n{image_content}"

        except Exception as e:
            print(f"❌ Error processing PDF: {str(e)}")
            all_content = f"Error processing document: {str(e)}"

        return {
            "text": all_content,
            "metadata": file_metadata,
            "tables": tables,
            "images": images
        }
    
    def _extract_chunks(self, pdf_stream: BytesIO) -> List[Any]:
        """Extract chunks from a PDF using Unstructured."""
        kwargs = {
            "chunking_strategy": "by_title",
            "extract_images": self.settings["include_images"],
            "infer_table_structure": True,
            "strategy": "hi_res",
            "extract_image_block_types": ["Image"],
            "extract_image_block_to_payload": True,
            "max_characters": 10000,
            "combine_text_under_n_chars": 2000,
            "new_after_n_chars": 6000,
        }
        return partition_pdf(file=pdf_stream, **kwargs)

    def _separate_chunks(self, chunks: List[Any]) -> tuple:
        """Separate chunks into texts, tables, and images."""
        texts, tables, images = [], [], []

        for el in chunks:
            elements = []
            if isinstance(el, CompositeElement):
                elements = getattr(el.metadata, "orig_elements", []) or []
                if not elements:
                    elements = [el]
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

    def _format_tables(self, tables: List[Table]) -> str:
        """Format tables for inclusion in the document."""
        formatted_tables = []

        for i, table in enumerate(tables):
            try:
                table_number = i + 1
                metadata = getattr(table, 'metadata', {})
                table_page = getattr(metadata, 'page_number', 'Unknown')

                table_header = f"Table {table_number} (Page {table_page}):"
                table_content = self._table_to_markdown(table)
                formatted_tables.append(f"{table_header}\n{table_content}")
            except Exception as e:
                print(f"Warning: Error formatting table {i}: {e}")
                continue

        return "\n\n".join(formatted_tables)
    
    def _table_to_markdown(self, table: Table) -> str:
        """Convert an unstructured Table to markdown format."""
        if not hasattr(table, 'rows') or not table.rows:
            return ""
        
        markdown = []
        
        header = " | ".join([str(cell).strip() for cell in table.rows[0]])
        markdown.append(f"| {header} |")
        
        separator = " | ".join(["---" for _ in table.rows[0]])
        markdown.append(f"| {separator} |")
        
        for row in table.rows[1:]:
            row_str = " | ".join([str(cell).strip() for cell in row])
            markdown.append(f"| {row_str} |")
        
        return "\n".join(markdown)

    def _format_images(self, images: List[Image]) -> str:
        """Format images for inclusion in the document."""
        image_descriptions = []

        for i, image in enumerate(images):
            try:
                metadata = getattr(image, 'metadata', {})

                if hasattr(metadata, 'page_number'):
                    page_number = metadata.page_number
                elif isinstance(metadata, dict):
                    page_number = metadata.get('page_number', 'Unknown')
                else:
                    page_number = 'Unknown'

                description = f"Image {i + 1} (Page {page_number}): An image appears in the document at this location."
                image_descriptions.append(description)
            except Exception as e:
                print(f"Warning: Error processing image {i}: {e}")
                continue

        return "\n".join(image_descriptions)

    def create_chunks_from_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Create text chunks for embedding with metadata attached."""
        if not metadata:
            metadata = {}
            
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings["chunk_size"],
            chunk_overlap=self.settings["chunk_overlap"],
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_text(text)
        
        chunk_dicts = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_id"] = i
            chunk_metadata["chunk_count"] = len(chunks)
            
            chunk_dicts.append({
                "text": chunk,
                "metadata": chunk_metadata
            })
            
        return chunk_dicts

    def process_multiple_pdfs(self, pdf_files: List[UploadedFileMimic]) -> List[Dict[str, Any]]:
        """Process multiple PDF files in parallel."""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.settings["nr_of_workers"]) as executor:
            futures = {executor.submit(self.process_pdf, pdf_file): pdf_file for pdf_file in pdf_files}
            
            for future in futures:
                pdf_file = futures[future]
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"Error processing {pdf_file.name}: {str(e)}")
        
        return results

    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        text = re.sub(r'\n\s*[^a-zA-Z0-9\s]{3,}\s*\n', '\n', text)
        
        return text.strip()
    
    def prepare_documents_for_embedding(self, processed_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare processed documents for embedding by chunking and attaching metadata."""
        all_chunks = []
        
        for doc in processed_results:
            text = doc["text"]
            metadata = doc["metadata"]
            
            cleaned_text = self.clean_text(text)
            chunks = self.create_chunks_from_text(cleaned_text, metadata)
            all_chunks.extend(chunks)
            
        return all_chunks