import io
import os
import re
import datetime
import pdfplumber
import pandas as pd
import argostranslate.package
import argostranslate.translate
import camelot

from io import BytesIO
from concurrent.futures import ProcessPoolExecutor
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict, Tuple, Optional, Union
from src.data_access.UploadedFileMimic import UploadedFileMimic


class DocumentProcessor:
    """Processes PDFs, extracts text, and handles tables."""

    def __init__(self, settings=None):
        self.default_settings = {
            "invalid table threshold % filled": 25,
            "replace nr of patterns in text": 4,
            "chunk size": 1024,
            "chunk overlap %": 20,
            "nr of workers": 1,
            "include TOC": False,
            "include tables": True,  # Instelling om tabellen te includeren
        }
        # Als er aangepaste instellingen zijn, werk de standaardinstellingen bij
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

    def extract_tables_with_camelot(self, pdf_path: str) -> List[pd.DataFrame]:
        """Use Camelot to extract tables from a PDF."""
        tables = camelot.read_pdf(pdf_path, pages='all')
        return [table.df for table in tables]

    def extract_information_parallel(self, pdf_path: Union[str, BytesIO], max_pages: Optional[int] = None) -> Tuple[
        List[pd.DataFrame], List[Tuple[int, str]]]:
        """Extract text and tables from a PDF in parallel."""
        all_tables = self.extract_tables_with_camelot(pdf_path)
        all_texts = self.extract_text_with_pdfplumber(pdf_path, max_pages)
        return all_tables, all_texts

    def extract_text_with_pdfplumber(self, pdf_path: Union[str, BytesIO], max_pages: Optional[int] = None) -> List[
        Tuple[int, str]]:
        """Extract text from a PDF using pdfplumber."""
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)

        if max_pages is None or max_pages > total_pages:
            max_pages = total_pages

        all_texts = []
        for page_number in range(max_pages):
            page = pdf.pages[page_number]
            text = page.extract_text()
            all_texts.append((page_number + 1, text))

        return all_texts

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

    def process_pdf_text(self, pdf_file: UploadedFileMimic) -> Tuple[str, datetime.datetime, str]:
        """Process a PDF file and extract text and tables."""
        with io.BytesIO(pdf_file.read()) as pdf_stream:
            tables = self.extract_tables_with_camelot(pdf_stream)
            texts = self.extract_text_with_pdfplumber(pdf_stream)

        combined_text = "\n".join([text[1] for text in texts])
        last_updated = getattr(pdf_file, 'last_updated', None)
        return pdf_file.name, last_updated, combined_text

    def is_valid_table(self, df: pd.DataFrame) -> bool:
        """Check if a table is valid."""
        df = df.apply(lambda col: col.map(lambda x: self.remove_patterns(str(x)) if pd.notna(x) else x))
        df.columns = df.columns.map(lambda x: None if x == '' or pd.isna(x) else x)
        df = df.apply(lambda x: x.map(lambda cell: None if cell == '' else cell))
        if df.empty:
            return False

        total_cells = df.size
        threshold_value = total_cells * (100 - self.settings["invalid table threshold % filled"]) / 100

        column_names_invalid = df.columns.to_series().map(lambda x: x is None or pd.isna(x) or str(x).strip() == '')
        if column_names_invalid.sum() >= len(df.columns) * (
                100 - self.settings["invalid table threshold % filled"]) / 100:
            return False

        is_invalid = lambda x: x is None or pd.isna(x) or str(x).strip() == ''

        values_invalid = df.apply(lambda col: col.apply(is_invalid))
        if values_invalid.sum().sum() >= threshold_value:
            return False

        return True

    def remove_patterns(self, text: str, nr_patterns: int = 4) -> str:
        """Remove unnecessary patterns from text."""
        if not text:
            return ''
        text = re.sub(r'\(cid:\d+\)', '', text)
        text = re.sub(fr'[.\s]{{{nr_patterns},}}', '...', text)
        return text.strip()
    
    print("✅ DocumentProcessor ran successfully")