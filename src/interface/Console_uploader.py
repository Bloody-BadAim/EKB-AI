import warnings
import logging
from tqdm import tqdm
import time

# Configure logging to suppress warnings
logging.getLogger('pdfminer').setLevel(logging.ERROR)
logging.getLogger('PIL').setLevel(logging.ERROR)
logging.getLogger('unstructured').setLevel(logging.ERROR)

# Suppress all warnings
warnings.filterwarnings("ignore")

# Suppress specific warnings
warnings.filterwarnings("ignore", message="CropBox missing from /Page, defaulting to MediaBox")
warnings.filterwarnings("ignore", category=UserWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*")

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
    try:
        if include_tables and tables:
            # Convert tables to strings if they're not already
            tables_text = []
            for table in tables:
                if isinstance(table, str):
                    tables_text.append(table)
                else:
                    # Try to get HTML representation or convert to string
                    try:
                        html = getattr(table.metadata, "text_as_html", None)
                        if html:
                            tables_text.append(html)
                        else:
                            tables_text.append(str(table))
                    except:
                        tables_text.append(str(table))
            
            tables_text = "\n\n".join(tables_text)
            combined = f"{texts}\n\n=== TABLES ===\n\n{tables_text}"
        else:
            combined = texts
        return combined
    except Exception as e:
        print(f"Warning: Error combining data: {e}")
        return texts  # Return just the text if there's an error with tables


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

    print("\n" + "="*50)
    print("Starting PDF Processing Pipeline")
    print("="*50)

    for file in files:
        print(f"\nProcessing file: {file.name}")
        try:
            # Process PDF and extract content
            document_processor = DocumentProcessor(settings)
            result = document_processor.process_pdf(file)
            
            # Get extracted content
            text_content = result.get("text", "")
            tables = result.get("tables", [])
            
            if not text_content:
                print("❌ No text content extracted from PDF")
                continue
            
            # Combine extracted data
            print("\nCombining extracted content...")
            combined = combine_extracted_data(settings, tables, text_content)
            print(f"✓ Combined text length: {len(combined)} characters")

            # Translate to English
            print("\nTranslating content to English...")
            combined_translated = translate_text_to_english(settings, combined)
            print(f"✓ Translated text length: {len(combined_translated)} characters")

            # Create text chunks
            print("\nCreating text chunks...")
            chunks = create_chunks_from_text(settings, combined_translated, file.name)
            print(f"✓ Created {len(chunks)} text chunks")

            all_text_chunks.extend(chunks)
        except Exception as e:
            print(f"❌ Error processing file {file.name}: {e}")
            continue

    if not all_text_chunks:
        print("\n❌ No text chunks were created from any files")
        return

    # Create vector store for all chunks
    print("\n" + "="*50)
    print("Creating Vector Store")
    print("="*50)
    
    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print(f"\nProcessing {len(all_text_chunks)} chunks...")
    
    try:
        # Create vector store
        vectorstore = vector_store_manager.create_vectorstore_from_chunks(all_text_chunks, embeddings_model)

        # Save the vector store
        if vectorstore:
            print("\nSaving vector store...")
            vector_store_manager.handle_results(
                vectorstore=vectorstore,
                previous_vectorstore=None,
                pdf_docs=files,
                nr_file_processing=1,
                total_files=len(files),
                department_to_save=department,
                save_as="vectorstore"
            )
            print("✓ Vector store created and saved successfully!")
        else:
            print("❌ No vector store created. Check the input files and settings.")
    except Exception as e:
        print(f"❌ Error creating vector store: {e}")

    print("\n" + "="*50)
    print("Processing Complete!")
    print("="*50 + "\n")

def process_documents_and_vectorstore():
    """
    Main logic to handle the toggle between creating a vector store or processing a document.
    """
    toggle = 1
    print("Starting document processing...")

    home_dir = get_home_directory()
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    print("Project root directory:", PROJECT_ROOT)

    data_directory = PROJECT_ROOT / "Data"
    if not data_directory.exists():
        data_directory.mkdir(exist_ok=True)
        print(f"Created data directory: {data_directory}")

    files_directory_path = str(data_directory)
    single_file_path = str(data_directory / "AttentionIsAllYouNeed.pdf")
    print(f"Looking for file at: {single_file_path}")

    settings_path = PROJECT_ROOT / "src/settings.json"
    if not settings_path.exists():
        print(f"Settings file not found at {settings_path}")
        settings = {
            "chunk size": 1024,
            "chunk overlap %": 20,
            "nr of workers": 1,
            "include tables": True,
            "include images": True
        }
    else:
        file_handler = FileHandler()
        settings = file_handler.read_data(file_path=str(settings_path))
    print("Using settings:", settings)

    vector_store_manager = VectorStoreManager(settings)
    document_processor = DocumentProcessor(settings)

    if toggle == 0:
        print("Processing multiple files...")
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
        print("Processing single file...")
        if not os.path.exists(single_file_path):
            print(f"File does not exist: {single_file_path}")
            return

        print(f"Found file: {single_file_path}")
        # To process a single file, create an UploadedFileMimic from it
        with open(single_file_path, 'rb') as pdf_file:
            pdf_data = pdf_file.read()
            print(f"Read {len(pdf_data)} bytes from file")

        file_id = os.path.basename(single_file_path)
        name = os.path.basename(single_file_path)
        last_updated = datetime.datetime.fromtimestamp(os.path.getmtime(single_file_path))
        mime_type = "application/pdf"
        size = os.path.getsize(single_file_path)

        print(f"Creating UploadedFileMimic for {name}")
        uploaded_file = UploadedFileMimic(
            file_id=file_id,
            name=name,
            last_updated=last_updated,
            type=mime_type,
            size=size,
            data=pdf_data
        )

        print("Creating vector store with extraction...")
        create_vector_store_with_extraction([uploaded_file], settings, "test_department")
        print("Vector store creation completed.")

if __name__ == "__main__":
    print("Starting console uploader...")
    VenvManager.activate_venv()
    process_documents_and_vectorstore()
    print("Console uploader completed.")
