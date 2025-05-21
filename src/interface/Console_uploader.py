import sys
import os
from pathlib import Path
import subprocess
import datetime
from io import BytesIO

from langchain_huggingface import HuggingFaceEmbeddings

from src.utils.VenvManager import VenvManager
from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.UploadedFileMimic import UploadedFileMimic


def get_home_directory():
    """
    Returns the home directory of the current user.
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
    file_handler = FileHandler()
    return file_handler.get_documents_from_directory(directory_path)


def extract_pdf_information_from_uploaded_file(uploaded_file, settings):
    """
    Extracts tables and text content from an UploadedFileMimic object using Unstructured.

    Args:
        uploaded_file (UploadedFileMimic): The uploaded file mimic instance containing PDF data.
        settings (dict): The settings used by the document processor.

    Returns:
        tuple: A tuple containing tables and text content.
    """
    document_processor = DocumentProcessor(settings)
    result = document_processor.process_pdf(uploaded_file)
    tables = result.get("tables", [])
    text = result.get("text", "")
    return tables, text


def combine_extracted_data(settings, tables, texts, include_tables=True):
    """
    Combines the extracted tables and text content into a single document.

    Args:
        settings (dict): The settings used by the document processor.
        tables (list): A list of extracted tables from the PDF.
        texts (str): The extracted text content from the PDF.
        include_tables (bool, optional): to include tables in the combined document. Default is True.

    Returns:
        str: The combined text and table content as a single document.
    """
    if include_tables and tables:
        tables_text = "\n\n".join(tables)
        combined = f"{texts}\n\n=== TABLES ===\n\n{tables_text}"
    else:
        combined = texts
    return combined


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

    # Parse the last_updated date or use current date if not available
    try:
        last_updated = datetime.datetime.strptime("30-11-1996", "%d-%m-%Y")
    except:
        last_updated = datetime.datetime.now()

    return document_processor.create_chunks_from_text(combined_translated, file_name=single_file_path,
                                                      last_updated=last_updated)


def create_vector_store_with_extraction(files, settings, department):
    """
    Creates a vector store by extracting text and tables from the provided files.

    Args:
        files (list): A list of UploadedFileMimic files to process.
        settings (dict): The settings used to configure the vector store.
        department (str): The department for which the vector store is being created.
    """
    vector_store_manager = VectorStoreManager(settings)
    all_text_chunks = []
    all_tables = []

    for file in files:
        print(f"Processing file: {file.name}")
        try:
            # Extract tables and text using the new function
            tables, texts = extract_pdf_information_from_uploaded_file(file, settings)
            print(f"Extracted {len(tables)} tables and {len(texts)} characters of text")

            # Combine extracted data
            combined = combine_extracted_data(settings, tables, texts)
            print(f"Combined text length: {len(combined)} characters")

            # Translate to English
            combined_translated = translate_text_to_english(settings, combined)
            print(f"Translated text length: {len(combined_translated)} characters")

            # Create text chunks
            chunks = create_chunks_from_text(settings, combined_translated, file.name)
            print(f"Created {len(chunks)} text chunks")

            all_text_chunks.extend(chunks)
            all_tables.extend(tables)
        except Exception as e:
            print(f"Error processing file {file.name}: {e}")

    # Create vector stores for text chunks
    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    text_vectorstore = vector_store_manager.create_vectorstore_from_chunks(all_text_chunks, embeddings_model)

    # Create vector store for tables
    table_vectorstore = vector_store_manager.process_and_embed_tables(all_tables, embeddings_model)

    # Combine text and table vector stores
    final_vectorstore = None
    if text_vectorstore and table_vectorstore:
        text_vectorstore.merge_from(table_vectorstore)
        final_vectorstore = text_vectorstore
    elif text_vectorstore:
        final_vectorstore = text_vectorstore
    elif table_vectorstore:
        final_vectorstore = table_vectorstore

    # Save the final vector store
    if final_vectorstore:
        vector_store_manager.handle_results(
            vectorstore=final_vectorstore,
            previous_vectorstore=None,
            pdf_docs=files,
            nr_file_processing=1,
            total_files=len(files),
            department_to_save=department,
            save_as="vectorstore"
        )
        print("Vector store created and saved successfully!")
    else:
        print("No vector store created. Check the input files and settings.")

def process_documents_and_vectorstore():
    """
    Main logic to handle the toggle between creating a vector store or processing a document.
    """
    toggle = 1

    home_dir = get_home_directory()
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    print("Project root directory:", PROJECT_ROOT)

    data_directory = PROJECT_ROOT / "Data"
    if not data_directory.exists():
        data_directory.mkdir(exist_ok=True)
        print(f"Created data directory: {data_directory}")

    files_directory_path = str(data_directory)
    single_file_path = str(data_directory / "AttentionIsAllYouNeed.pdf")

    settings_path = PROJECT_ROOT / "src/settings.json"
    if not settings_path.exists():
        print(f"Settings file not found at {settings_path}")
        settings = {
            "chunk size": 1024,
            "chunk overlap %": 20,
            "nr of workers": 1,
            "include tables": True
        }
    else:
        file_handler = FileHandler()
        settings = file_handler.read_data(file_path=str(settings_path))

    vector_store_manager = VectorStoreManager(settings)
    document_processor = DocumentProcessor(settings)

    if toggle == 0:
        if not os.path.exists(files_directory_path):
            print(f"Directory does not exist: {files_directory_path}")
            return

        files = get_files_from_directory(files_directory_path)
        if not files:
            print(f"No files found in {files_directory_path}")
            return

        print(f"Creating vector store from {len(files)} files")
        vector_store_manager.create_vectorstore_from_pdf(files, document_processor)

    elif toggle == 1:
        if not os.path.exists(single_file_path):
            print(f"File does not exist: {single_file_path}")
            return

        # To process a single file, create an UploadedFileMimic from it
        with open(single_file_path, 'rb') as pdf_file:
            pdf_data = pdf_file.read()

        file_id = os.path.basename(single_file_path)
        name = os.path.basename(single_file_path)
        last_updated = datetime.datetime.fromtimestamp(os.path.getmtime(single_file_path))
        mime_type = "application/pdf"
        size = os.path.getsize(single_file_path)

        uploaded_file = UploadedFileMimic(
            file_id=file_id,
            name=name,
            last_updated=last_updated,
            type=mime_type,
            size=size,
            data=pdf_data
        )

        print(f"Processing file: {single_file_path}")
        vector_store_manager.create_vectorstore_from_pdf([uploaded_file], document_processor)

if __name__ == "__main__":
    print("Starting document processing pipeline...")
    VenvManager.activate_venv()
    process_documents_and_vectorstore()
