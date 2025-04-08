import sys
sys.path.insert(0, 'C:/gitlab/Semester 4/piipuurooyuu78')
import os
from pathlib import Path
import subprocess  # <-- Add this


from src.utils.VenvManager import VenvManager
from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager
from io import BytesIO

import os
import datetime
from io import BytesIO




def get_home_directory():
    """
    Returns the home directory of the current user.

    Returns:
        str: The path to the home directory.
    """
    return os.path.expanduser("~")


def get_files_from_directory(directory_path):
    """
    Retrieves documents from the specified directory.

    Args:
        directory_path (str): The path of the directory to get documents from.

    Returns:
        list: A list of documents found in the specified directory.
    """
    print("Huidige werkdirectory:", os.getcwd())
    print("Zoekt naar bestand:", os.path.abspath("../settings.json"))
    file_handler = FileHandler()
    return file_handler.get_documents_from_directory(directory_path)


def create_vector_store(files, settings, department='Test'):
    """
    Creates a new vector store using the provided files and settings.

    Args:
        files (list): A list of files to be included in the vector store.
        settings (dict): The settings used to configure the vector store.
        department (str, optional): The department for which the vector store is being created. Default is 'Test'.
    """
    vector_store_manager = VectorStoreManager(settings)
    vector_store_manager.create_new_saved_vectorstore(
        save_as='save_as',
        files=files,
        department=department,
    )


def extract_pdf_information(pdf_path, settings):
    """
    Extracts tables and text content from a PDF file.

    Args:
        pdf_path (str): The path to the PDF file to extract information from.
        settings (dict): The settings used by the document processor.

    Returns:
        tuple: A tuple containing tables, text content, and excluded table of contents.
    """
    document_processor = DocumentProcessor(settings)
    with open(pdf_path, 'rb') as pdf_file:
        pdf_stream = BytesIO(pdf_file.read())
        return document_processor.extract_information_parallel(pdf_stream, max_pages=None)


def combine_extracted_data(settings, tables, texts, include_tables=False):
    """
    Combines the extracted tables and text content into a single document.

    Args:
        settings (dict): The settings used by the document processor.
        tables (list): A list of extracted tables from the PDF.
        texts (list): A list of extracted text content from the PDF.
        include_tables (bool, optional): to include tables in the combined document. Default is False.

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
    return document_processor.create_chunks_from_text(combined_translated, file_name=single_file_path,
                                                      last_updated=datetime.datetime.strptime("30-11-1996", "%d-%m-%Y"))


def process_documents_and_vectorstore():
    """
    Main logic to handle the toggle between creating a vector store or processing a document.

    If toggle is 0, it creates a new vector store from documents in the Downloads folder.
    If toggle is 1, it processes a specific PDF file, extracts information, translates, and creates text chunks.
    """
    toggle = 0

    home_dir = get_home_directory()

    files_directory_path = os.path.join(home_dir, "Downloads")
    single_file_path = r"srcOLD/pdf--faiss-databases/Test/(1 of 1)save_as___24-02-2025___sentence-transformersSLASHall-MiniLM-L6-v2/pdfs"

    file_handler = FileHandler()
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    settings_path = os.path.join(BASE_DIR, "settings.json")

    print("Instellingen bestand wordt gezocht op:", settings_path)
    settings = file_handler.read_data(file_path=settings_path)

    if toggle == 0:
        files = get_files_from_directory(files_directory_path)
        create_vector_store(files, settings)
    elif toggle == 1:
        tables, texts, excluded_table_of_contents = extract_pdf_information(single_file_path, settings)
        combined = combine_extracted_data(settings, tables, texts)
        combined_translated = translate_text_to_english(settings, combined)
        create_chunks_from_text(settings, combined_translated, single_file_path)


if __name__ == "__main__":
    VenvManager.activate_venv()
    process_documents_and_vectorstore()