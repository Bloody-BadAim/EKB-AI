import io
import os
import re
import datetime
import pdfplumber
import pandas as pd
import argostranslate.package
import argostranslate.translate
import warnings
import base64
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Tuple, Optional, Union, Any, Set

from unstructured.documents.elements import (
    Element, CompositeElement, NarrativeText, Table, Image
)
from unstructured.partition.pdf import partition_pdf
from src.data_access.UploadedFileMimic import UploadedFileMimic

# Suppress PDF processing warnings
warnings.filterwarnings("ignore", message="CropBox missing from /Page, defaulting to MediaBox")
warnings.filterwarnings("ignore", category=UserWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*")

class DocumentProcessor:
    """
    Processes PDF documents to extract text, tables, and images.
    Prepares extracted content for vectorization and embedding.
    """

    def __init__(self, settings=None):
        self.default_settings = {
            "chunk_size": 1024,
            "chunk_overlap": 200,
            "nr_of_workers": 4,
            "include_tables": True,
            "include_images": True,
            "image_caption_model": None,  # Can be set to a model name if image captioning is desired
            "table_extraction_mode": "unstructured",  # Options: "unstructured", "camelot", "pdfplumber"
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

    def process_pdf(self, pdf_file: UploadedFileMimic) -> Dict[str, Any]:
        """
        Process a PDF file and extract text, tables, and images.
        
        Args:
            pdf_file: The PDF file to process
            
        Returns:
            Dictionary containing extracted text, tables and image information
        """
        text_content = ""
        tables = []
        images = []
        file_metadata = {
            "filename": pdf_file.name,
            "filesize": len(pdf_file.read()),
            "processed_date": datetime.datetime.now().isoformat(),
        }
        
        # Reset file pointer after getting size
        pdf_file.seek(0)
        
        try:
            print(f"Processing PDF: {pdf_file.name}")
            with BytesIO(pdf_file.read()) as pdf_stream:
                # Extract content using Unstructured library
                chunks = self.extract_chunks_with_unstructured(pdf_stream)
                
                # Separate chunks into texts, tables, and images
                texts, tables, images = self.separate_chunks(chunks)
                
                # Process text content
                text_content = "\n".join([text.text for text in texts])
                print(f"✓ Extracted {len(text_content)} characters of text")
                
                # Process tables if enabled
                table_content = ""
                if self.settings["include_tables"] and tables:
                    try:
                        table_content = self.process_tables(tables, pdf_stream)
                        print(f"✓ Extracted {len(tables)} tables")
                    except Exception as e:
                        print(f"Warning: Error processing tables: {e}")
                
                # Process images if enabled
                image_content = ""
                if self.settings["include_images"] and images:
                    try:
                        image_content = self.process_images(images)
                        print(f"✓ Extracted {len(images)} images")
                    except Exception as e:
                        print(f"Warning: Error processing images: {e}")
                
                # Combine all content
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
    
    def extract_chunks_with_unstructured(self, pdf_path: Union[str, BytesIO]) -> List[Any]:
        """
        Extract chunks from a PDF using Unstructured with advanced chunking strategy.
        
        Args:
            pdf_path: Path to PDF file or BytesIO object
            
        Returns:
            List of extracted chunks (text, tables, images)
        """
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

        if isinstance(pdf_path, BytesIO):
            chunks = partition_pdf(file=pdf_path, **kwargs)
        else:
            chunks = partition_pdf(filename=pdf_path, **kwargs)

        return chunks

    def separate_chunks(self, chunks: List[Any]) -> Tuple[List[Any], List[Any], List[Any]]:
        """
        Separate chunks into texts, tables, and images, even when using chunking.
        
        Args:
            chunks: List of chunks from unstructured
            
        Returns:
            Tuple of (texts, tables, images)
        """
        texts, tables, images = [], [], []

        for el in chunks:
            elements = []
            if isinstance(el, CompositeElement):
                elements = getattr(el.metadata, "orig_elements", []) or []
                # If no orig_elements, add the composite element itself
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

    def process_tables(self, tables: List[Any], pdf_stream: BytesIO = None) -> str:
        """
        Process tables based on the selected extraction mode.
        
        Args:
            tables: List of table elements from unstructured
            pdf_stream: Optional PDF stream for alternative extraction methods
            
        Returns:
            Formatted table content as string
        """
        if self.settings["table_extraction_mode"] == "unstructured":
            return self.format_unstructured_tables(tables)
        elif self.settings["table_extraction_mode"] == "pdfplumber" and pdf_stream:
            return self.extract_tables_with_pdfplumber(pdf_stream)
        elif self.settings["table_extraction_mode"] == "camelot" and pdf_stream:
            # Would need to implement camelot extraction if desired
            return self.format_unstructured_tables(tables)
        else:
            return self.format_unstructured_tables(tables)

    def format_unstructured_tables(self, tables: List[Table]) -> str:
        """
        Format Unstructured tables for inclusion in the document.
        
        Args:
            tables: List of Table objects from unstructured
            
        Returns:
            Formatted table content as string
        """
        formatted_tables = []

        for i, table in enumerate(tables):
            try:
                # Get table metadata
                table_number = i + 1
                metadata = getattr(table, 'metadata', {})
                table_page = getattr(metadata, 'page_number', 'Unknown')

                # Format table header
                table_header = f"Table {table_number} (Page {table_page}):"

                # Get table content as markdown
                table_content = self.table_to_markdown(table)

                # Add to formatted tables
                formatted_tables.append(f"{table_header}\n{table_content}")
            except Exception as e:
                print(f"Warning: Error formatting table {i}: {e}")
                continue

        return "\n\n".join(formatted_tables)
    
    def table_to_markdown(self, table: Table) -> str:
        """
        Convert an unstructured Table to markdown format.
        
        Args:
            table: An unstructured Table object
            
        Returns:
            Table in markdown format
        """
        if not hasattr(table, 'rows') or not table.rows:
            return ""
        
        markdown = []
        
        # Add header row
        header = " | ".join([str(cell).strip() for cell in table.rows[0]])
        markdown.append(f"| {header} |")
        
        # Add separator
        separator = " | ".join(["---" for _ in table.rows[0]])
        markdown.append(f"| {separator} |")
        
        # Add data rows
        for row in table.rows[1:]:
            row_str = " | ".join([str(cell).strip() for cell in row])
            markdown.append(f"| {row_str} |")
        
        return "\n".join(markdown)

    def extract_tables_with_pdfplumber(self, pdf_stream: BytesIO) -> str:
        """
        Extract tables from PDF using pdfplumber.
        
        Args:
            pdf_stream: PDF file as BytesIO object
            
        Returns:
            Formatted table content as string
        """
        formatted_tables = []
        pdf_stream.seek(0)
        
        try:
            with pdfplumber.open(pdf_stream) as pdf:
                for i, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    for j, table in enumerate(tables):
                        if table and any(any(cell for cell in row) for row in table):
                            # Convert to pandas DataFrame for easier handling
                            df = pd.DataFrame(table[1:], columns=table[0] if table[0] else None)
                            
                            # Format as markdown
                            table_md = df.to_markdown(index=False)
                            table_header = f"Table {j+1} (Page {i+1}):"
                            formatted_tables.append(f"{table_header}\n{table_md}")
        except Exception as e:
            print(f"Warning: Error extracting tables with pdfplumber: {e}")
        
        return "\n\n".join(formatted_tables)

    def process_images(self, images: List[Image]) -> str:
        """
        Process images extracted from PDF.

        Args:
            images: List of Image objects from unstructured

        Returns:
            Formatted image descriptions as string
        """
        image_descriptions = []

        for i, image in enumerate(images):
            try:
                # Get basic image metadata - fix the attribute access
                metadata = getattr(image, 'metadata', {})

                # Handle both dict and object-like metadata
                if hasattr(metadata, 'page_number'):
                    page_number = metadata.page_number
                elif isinstance(metadata, dict):
                    page_number = metadata.get('page_number', 'Unknown')
                else:
                    page_number = 'Unknown'

                # Generate a description for the image
                if self.settings["image_caption_model"]:
                    # This would require implementation of an image captioning model
                    description = f"Image {i + 1} (Page {page_number}): [AI-generated caption would appear here]"
                else:
                    # Basic description with metadata
                    description = f"Image {i + 1} (Page {page_number}): An image appears in the document at this location."

                image_descriptions.append(description)
            except Exception as e:
                print(f"Warning: Error processing image {i}: {e}")
                continue

        return "\n".join(image_descriptions)

    def create_chunks_from_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Create text chunks for embedding with metadata attached.
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach to each chunk
            
        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        if not metadata:
            metadata = {}
            
        # Initialize text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings["chunk_size"],
            chunk_overlap=self.settings["chunk_overlap"],
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Split text into chunks
        chunks = text_splitter.split_text(text)
        
        # Add metadata to each chunk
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
        """
        Process multiple PDF files in parallel.
        
        Args:
            pdf_files: List of PDF files to process
            
        Returns:
            List of processed PDF results
        """
        results = []
        
        # Process PDFs in parallel using ThreadPoolExecutor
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
        """
        Clean and normalize text.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove page number patterns
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove footer/header patterns (common in PDFs)
        text = re.sub(r'\n\s*[^a-zA-Z0-9\s]{3,}\s*\n', '\n', text)
        
        return text.strip()
    
    def prepare_documents_for_embedding(self, processed_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Prepare processed documents for embedding by chunking and attaching metadata.
        
        Args:
            processed_results: List of processed PDF results
            
        Returns:
            List of text chunks with metadata for embedding
        """
        all_chunks = []
        
        for doc in processed_results:
            text = doc["text"]
            metadata = doc["metadata"]
            
            # Clean text
            cleaned_text = self.clean_text(text)
            
            # Create chunks
            chunks = self.create_chunks_from_text(cleaned_text, metadata)
            all_chunks.extend(chunks)
            
        return all_chunks
