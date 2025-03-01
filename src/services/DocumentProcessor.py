# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:20:46 2025

@author: JasperV
"""
import io
import os
import re
import datetime
import pdfplumber
import pandas as pd
import argostranslate.package
import argostranslate.translate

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
            "include tables": False,
        }
        # If custom settings are provided, update the default settings
        if settings is not None:
            self.settings = {**self.default_settings, **settings}
        else:
            self.settings = self.default_settings

    @staticmethod
    def translate_nl_to_en(text):
        # Check if required languages are installed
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

        # Proceed with translation
        return argostranslate.translate.translate(text, "nl", "en")
    @staticmethod
    def translate_en_to_nl(text: str) -> str:
        """Translate text from English to Dutch."""
        return argostranslate.translate.translate(text, "en", "nl")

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
        last_page_number = 1
        updated_chunks = []
        last_seen_marker = None
        column_names = None

        for chunk in chunks:
            current_marker = None
            page_numbers = re.findall(r'<pagenumber:(\d+)>', chunk)
            chunk = re.sub(r'<pagenumber:(\d+)>', '', chunk)
            if page_numbers:
                first_page_number = int(page_numbers[0]) - 1
                last_page_number = int(page_numbers[-1])
            else:
                first_page_number = last_page_number

            if first_page_number == last_page_number:
                page_numbers = f"{first_page_number}"
            else:
                page_numbers = f"{first_page_number} - {last_page_number}"

            lines = chunk.split('\n')
            if last_seen_marker == "<table>" and column_names:
                chunk = f"\n<table>\n{column_names}\n{chunk}"
            for i, line in enumerate(lines):
                if "<table>" in line:
                    current_marker = "<table>"
                    if i + 2 < len(lines):
                        column_names = f"{lines[i + 1]}\n{lines[i + 2]}"
                elif "</table>" in line:
                    current_marker = "</table>"
            if current_marker is not None:
                last_seen_marker = current_marker

            if '/' in file_name or '\\' in file_name:
                location, name_only = file_name.rsplit('/', 1) if '/' in file_name else file_name.rsplit('\\', 1)
                updated_chunk = (
                    f"\nName of document: {name_only}\n"
                    f"Location of document: {location}\n"
                    f"Page numbers: {page_numbers}\n"
                    f"last updated: {last_updated}\n"
                    f"{chunk}"
                )
            else:
                name_only = file_name
                updated_chunk = (
                    f"Name of document: {name_only}\n"
                    f"Page numbers: {page_numbers}\n"
                    f"{chunk}"
                )
            updated_chunks.append(updated_chunk)
        return updated_chunks

    def process_pdf_text(self, pdf_file: UploadedFileMimic) -> Tuple[str, datetime.datetime, str]:
        """Process a PDF file and extract text."""
        with io.BytesIO(pdf_file.read()) as pdf_stream:
            tables, texts, excluded_table_of_contents = self.extract_information_parallel(pdf_stream)
        combined = self.combine_text_and_tables(tables, texts)
        last_updated = getattr(pdf_file, 'last_updated', None)
        return pdf_file.name, last_updated, combined

    def extract_information_parallel(self, pdf_path: Union[str, BytesIO], max_pages: Optional[int] = None) -> Tuple[List[pd.DataFrame], List[Tuple[int, str, List[Tuple[float, float, float, float]], List[Dict[str, Union[str, float]]]]], List[Tuple[int, str]]]:
        """Extract text and tables from a PDF in parallel."""
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)

        if max_pages is None or max_pages > total_pages:
            max_pages = total_pages

        cpu_count = os.cpu_count()
        chunk_size = max(1, max_pages // cpu_count)
        chunks = [(i, min(i + chunk_size, max_pages)) for i in range(0, max_pages, chunk_size)]

        results = []
        with ProcessPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
            futures = [
                executor.submit(
                    self.process_pdf,
                    pdf_path,
                    start,
                    end,
                )
                for start, end in chunks
            ]
            for future in futures:
                results.append(future.result())

        all_tables = [table for result in results for table in result[0]]
        all_texts = [text for result in results for text in result[1]]
        all_table_of_contents = [table_of_contents for result in results for table_of_contents in result[2]]

        return all_tables, all_texts, all_table_of_contents

    def process_pdf(self, pdf_path: Union[str, BytesIO], start_page: int, end_page: int) -> Tuple[List[pd.DataFrame], List[Tuple[int, str, List[Tuple[float, float, float, float]], List[Dict[str, Union[str, float]]]]], List[Tuple[int, str]]]:
        """Process a single PDF page range."""
        all_tables = []
        all_texts = []
        excluded_TOC = []
        page_tables = []
        table_bboxes = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_number in range(start_page, end_page):
                page = pdf.pages[page_number]
                if self.settings["include tables"]:
                    tables = page.find_tables()
                    page_tables = []
                    table_bboxes = []
                    for table in tables:
                        table_data = table.extract()
                        if table_data:
                            df = pd.DataFrame(table_data[1:], columns=table_data[0])
                            if self.is_valid_table(df, invalid_table_threshold=self.settings["invalid table threshold % filled"]):
                                df = self.preprocess_df(df, replace_nr_patterns=self.settings["replace nr of patterns in text"])
                                df['PageNumber'] = page_number + 1
                                df['bbox'] = [table.bbox] * len(df)
                                page_tables.append(df)
                                table_bboxes.append(table.bbox)
                elif not self.settings["include tables"]:
                    tables = page.find_tables()
                    page_tables = []
                    table_bboxes = []
                    for table in tables:
                        empty_df = pd.DataFrame({'PageNumber': [page_number + 1], 'bbox': [table.bbox]})
                        page_tables.append(empty_df)
                        table_bboxes.append(table.bbox)    
                words = page.extract_words()
                text = ' '.join(word['text'] for word in words
                                if not any(bbox[0] <= word['x0'] < bbox[2] and bbox[1] <= word['top'] < bbox[3]
                                              for bbox in table_bboxes))
                            
                potential_table_of_contents = ' '.join(word['text'] for word in words)
                if self.settings["include TOC"] or not self.is_table_of_contents(potential_table_of_contents):
                    all_texts.append((page_number + 1, text, table_bboxes, words))
                    for table in page_tables:
                         all_tables.extend([table])
                elif not self.settings["include TOC"]:
                    excluded_TOC.append((page_number + 1, potential_table_of_contents)) 
                    
        return all_tables, all_texts, excluded_TOC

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
        if column_names_invalid.sum() >= len(df.columns) * (100 - self.settings["invalid table threshold % filled"]) / 100:
            return False

        is_invalid = lambda x: x is None or pd.isna(x) or str(x).strip() == ''
        
        values_invalid = df.apply(lambda col: col.apply(is_invalid))
        if values_invalid.sum().sum() >= threshold_value:
            return False

        return True

    def preprocess_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess a DataFrame."""
        df = df.apply(lambda col: col.map(lambda x: self.remove_patterns(str(x), self.settings["replace nr of patterns in text"]) if pd.notna(x) else x))
        df.columns = df.columns.map(lambda x: None if x == '' or pd.isna(x) else x)
        df = df.apply(lambda x: x.map(lambda cell: None if cell == '' else cell))
        df.columns = pd.Series(df.columns).ffill()
        df.columns = pd.Series(df.columns).bfill()
        df = df.ffill(axis=1)
        df = df.bfill(axis=1)
        df = df.ffill(axis=0)
        df = df.bfill(axis=0)
        df = df.loc[:, ~df.T.duplicated(keep='first')]
        return df

    def is_table_of_contents(self, input_data: Union[str, pd.DataFrame], nr_patterns: int = 6, nr_occurences: int = 4) -> bool:
        """Check if the input data is a table of contents."""
        def count_pattern_occurrences(text: str, patterns: List[str], nr_patterns: int) -> int:
            text_lower = str(text).lower()
            total_occurrences = 0
            for pattern in patterns:
                occurrences = re.findall(fr'{pattern}{{{nr_patterns},}}', text_lower)
                total_occurrences += len(occurrences)
            return total_occurrences

        patterns = ['-', '_', '=', '~', r'\*', '·', r'[.\s]']
        toc_phrases = [
            'contents', 'table of contents', 'content', 'toc', 'list of contents', 'index', 'overview',
            'inhoud', 'inhoudsopgave', 'lijst van inhoud', 'overzicht'
        ]

        if isinstance(input_data, str):
            total_occurrences = 0
            text_lower = input_data.lower()
            if any(text_lower.strip().startswith(phrase) for phrase in toc_phrases):
                return True
            total_occurrences = count_pattern_occurrences(text_lower, patterns, nr_patterns)
            return total_occurrences >= nr_occurences
        elif isinstance(input_data, pd.DataFrame):
            total_occurrences = 0
            for column in input_data.columns:
                total_occurrences += count_pattern_occurrences(column, patterns, nr_patterns)
            for column in input_data.columns:
                for cell in input_data[column]:
                    total_occurrences += count_pattern_occurrences(cell, patterns, nr_patterns)
            return total_occurrences >= nr_occurences
        else:
            raise ValueError("Input must be a string or a DataFrame")
    # Define type aliases for readability
    BoundingBox = Tuple[float, float, float, float]  # Represents a bounding box (x0, y0, x1, y1)
    WordInfo = Dict[str, Union[str, float]]         # Represents word information (text, position, etc.)
    PageText = Tuple[int, str, List[BoundingBox], List[WordInfo]]  # Represents text and metadata for a page
    def combine_text_and_tables(self, tables: List[pd.DataFrame], texts: List[PageText], include_tables: bool = False) -> str:
        """Combine text and tables into a single string."""
        combined_texts = ""
        tables_by_page = {page_number: [] for page_number, _, _, _ in texts}
        for table in tables:
            page_number = table['PageNumber'].iloc[0]
            if page_number in tables_by_page:
                tables_by_page[page_number].append(table)
        
        for (page_number, text, table_bboxes, words) in texts:
            if page_number in tables_by_page:
                page_tables = sorted(tables_by_page[page_number], key=lambda df: df['bbox'].iloc[0][1])
                table_positions = [(df['bbox'].iloc[0][1], df['bbox'].iloc[0][3], self.dataframe_to_text(df)) for df in page_tables]
                text_segments = []
                last_word_index = 0
                
                for table_top, table_bottom, table_text in table_positions:
                    words_before_table = [word for word in words[last_word_index:] if word['bottom'] <= table_top]
                    if words_before_table:
                        segment_text = ' '.join(word['text'] for word in words_before_table)
                        text_segments.append(segment_text)
                        last_word_index += len(words_before_table)
                    if include_tables:
                        text_segments.append(f"\n<table>\n{table_text}\n</table>\n")
                    last_word_index = next((i for i, word in enumerate(words[last_word_index:], start=last_word_index) if word['top'] >= table_bottom), len(words))
                
                if last_word_index < len(words):
                    remaining_text = ' '.join(word['text'] for word in words[last_word_index:])
                    text_segments.append(remaining_text)
                
                combined_text = ' '.join(text_segments)
                combined_text = f"<pagenumber: {page_number}>\n{combined_text}\n"
                combined_texts += combined_text
            else:
                combined_texts += combined_text
    
        return self.remove_patterns(combined_texts)

    def dataframe_to_text(self, df: pd.DataFrame) -> str:
        """Convert a DataFrame to a text-based table."""
        df = df.drop(columns=['bbox'], errors='ignore')
        df = df.drop(columns=['PageNumber'], errors='ignore')
        df = df.apply(lambda col: col.map(lambda x: x.replace('\n', '\\n') if isinstance(x, str) else x))
        headers = ' :|: '.join(f"[{col}]" for col in df.columns)
        rows = []
        for _, row in df.iterrows():
            row_str = ' | '.join(str(val) for val in row)
            rows.append(row_str)
        table = f"{headers}\n" + '\n'.join(rows)
        return table

    def remove_patterns(self, text: str, nr_patterns: int = 4) -> str:
        """Remove unnecessary patterns from text."""
        if not text:
            return ''
        toc_start_pattern = re.compile(r'\b(?:Table\s+of\s+Contents|Contents|Index)\b', re.IGNORECASE)
        toc_start_match = toc_start_pattern.search(text)
        if toc_start_match:
            toc_start_index = toc_start_match.start()
            toc_end_pattern = re.compile(r'^\s*\d+\.\s+[A-Z][^\n]*|^\s*[A-Z][^\n]*', re.MULTILINE)
            toc_end_match = toc_end_pattern.search(text[toc_start_index:])
            if toc_end_match:
                toc_end_index = toc_end_match.start() + toc_start_index
                text = text[:toc_start_index] + text[toc_end_index:]
        text = re.sub(r'\(cid:\d+\)', '', text)
        text = re.sub(fr'[.\s]{{{nr_patterns},}}', '...', text)
        patterns = ['-', '_', '=', '~', r'\*', '·']
        for pattern in patterns:
            text = re.sub(fr'{pattern}{{{nr_patterns},}}', '...', text)
        text = re.sub(r'\s*:\s*', ':', text)
        text = re.sub(r':+', ':', text)
        return text.strip()