import sys
import os
from pathlib import Path
from io import BytesIO
import datetime

# Voeg de projectroot toe aan sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.VenvManager import VenvManager
from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager


def get_home_directory():
    """Returns the home directory of the current user."""
    return os.path.expanduser("~")


def get_pdf_files_from_directory(directory_path):
    """
    Retrieves all PDF files from the specified directory.

    Args:
        directory_path (str): The path of the directory to get PDF files from.

    Returns:
        list: A list of paths to PDF files found in the specified directory.
    """
    return [os.path.join(directory_path, file) for file in os.listdir(directory_path) if file.endswith(".pdf")]


def extract_pdf_information(pdf_path, settings):
    """
    Extracts tables and text content from a PDF file.

    Args:
        pdf_path (str): The path to the PDF file to extract information from.
        settings (dict): The settings used by the document processor.

    Returns:
        tuple: A tuple containing tables and text content.
    """
    document_processor = DocumentProcessor(settings)
    with open(pdf_path, 'rb') as pdf_file:
        print(f"Processing PDF: {pdf_file.name}")
        pdf_stream = BytesIO(pdf_file.read())
        return document_processor.process_pdf(pdf_stream, file_name=os.path.basename(pdf_path))


def combine_extracted_data(settings, tables, texts, include_tables=True):
    """
    Combines the extracted tables and text content into a single document.

    Args:
        settings (dict): The settings used by the document processor.
        tables (list): A list of extracted tables from the PDF.
        texts (list): A list of extracted text content from the PDF.
        include_tables (bool, optional): Whether to include tables in the combined document. Default is True.

    Returns:
        str: The combined text and table content as a single document.
    """
    document_processor = DocumentProcessor(settings)
    return document_processor.combine_text_and_tables(tables, texts, include_tables)


def translate_text_to_english(settings, combined_text):
    """
    Translates the combined document content from Dutch to English.

    Args:
        settings (dict): The settings used by the document processor.
        combined_text (str): The text content to be translated.

    Returns:
        str: The translated text in English.
    """
    document_processor = DocumentProcessor(settings)
    return document_processor.translate_nl_to_en(combined_text)


def create_chunks_from_text(settings, combined_translated, single_file_path):
    """
    Creates text chunks from the translated document content.

    Args:
        settings (dict): The settings used by the document processor.
        combined_translated (str): The translated document content.
        single_file_path (str): The path to the original file being processed.

    Returns:
        list: A list of text chunks created from the translated document content.
    """
    document_processor = DocumentProcessor(settings)
    return document_processor.create_chunks_from_text(
        combined_translated,
        file_name=single_file_path,
        last_updated=datetime.datetime.strptime("30-11-1996", "%d-%m-%Y")
    )


def process_all_pdfs_in_directory():
    """
    Processes all PDF files in the Data directory.
    """
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_directory = PROJECT_ROOT / "Data"

    file_handler = FileHandler()
    settings = file_handler.read_data(file_path=str(PROJECT_ROOT / "src" /"settings.json"))

    pdf_files = get_pdf_files_from_directory(data_directory)
    for pdf_file in pdf_files:
        print(f"Processing file: {pdf_file}")
        tables, texts = extract_pdf_information(pdf_file, settings)
        combined = combine_extracted_data(settings, tables, texts)
        combined_translated = translate_text_to_english(settings, combined)
        chunks = create_chunks_from_text(settings, combined_translated, pdf_file)

        # Verwerk afbeeldingen met context
        print("\nProcessing images with context...")
        DocumentProcessor.process_images_with_context(chunks, context=2)


if __name__ == "__main__":
    VenvManager.activate_venv()
    process_all_pdfs_in_directory()