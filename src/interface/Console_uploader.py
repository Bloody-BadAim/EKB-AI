import warnings
import logging
import os
import sys
import datetime
from pathlib import Path
from tqdm import tqdm

# Configure logging to suppress warnings
logging.getLogger('pdfminer').setLevel(logging.ERROR)
logging.getLogger('PIL').setLevel(logging.ERROR)
logging.getLogger('unstructured').setLevel(logging.ERROR)

# Suppress all warnings
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message="CropBox missing from /Page, defaulting to MediaBox")
warnings.filterwarnings("ignore", category=UserWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*CropBox.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*")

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


def create_uploaded_file_mimics(file_paths):
    """
    Create UploadedFileMimic objects from file paths.
    
    Args:
        file_paths (list): List of file paths to convert to UploadedFileMimic objects
        
    Returns:
        list: List of UploadedFileMimic objects
    """
    uploaded_files = []
    for file_path in file_paths:
        try:
            with open(file_path, 'rb') as f:
                file_content = f.read()
            
            # Create UploadedFileMimic object with new constructor
            uploaded_file = UploadedFileMimic(
                name=os.path.basename(file_path),
                content=file_content,
                last_updated=datetime.datetime.fromtimestamp(os.path.getmtime(file_path))
            )
            uploaded_files.append(uploaded_file)
            print(f"✓ Loaded file: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"❌ Error loading file {file_path}: {e}")
    
    return uploaded_files


def process_and_create_vectorstore(files, settings, store_name, category="default"):
    """
    Process files and create a vector store using the new RAG pipeline.
    
    Args:
        files (list): List of UploadedFileMimic objects to process
        settings (dict): Settings to configure the vector store manager
        store_name (str): Name for the vector store
        category (str): Category for organizing vector stores
        
    Returns:
        str: Path to the created vector store
    """
    # Get project root directory for absolute paths
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    
    # Get database directory from settings or use default
    db_dir = settings.get("database directory path", "pdf--faiss-databases")
    
    # Ensure database directory is an absolute path
    if not os.path.isabs(db_dir):
        db_dir = str(PROJECT_ROOT / db_dir)
    
    # Update settings to match the new VectorStoreManager format
    updated_settings = {
        "embeddings_model_path": settings.get("embeddings name", "sentence-transformers/all-MiniLM-L6-v2"),
        "database_directory": db_dir,  # Use absolute path
        "max_workers": settings.get("nr of workers", 4),
        "device": "cuda" if settings.get("use_cuda", True) else "cpu",
        "batch_size": 32,
        "normalize_embeddings": True
    }
    
    # Create document processor settings
    doc_processor_settings = {
        "chunk_size": settings.get("chunk size", 1024),
        "chunk_overlap": int(settings.get("chunk size", 1024) * settings.get("chunk overlap %", 20) / 100),
        "nr_of_workers": settings.get("nr of workers", 4),
        "include_tables": settings.get("include tables", True),
        "include_images": settings.get("include images", True),
        "table_extraction_mode": "unstructured"
    }
    
    # Initialize vector store manager with the updated settings
    vector_store_manager = VectorStoreManager(updated_settings)
    
    print("\n" + "="*50)
    print(f"Creating Vector Store: {store_name}")
    print(f"Database Directory: {db_dir}")
    print("="*50)
    
    try:
        # Use the new unified create_vectorstore method
        db_path = vector_store_manager.create_vectorstore(
            name=store_name,
            pdf_files=files,
            category=category
        )
        
        if db_path:
            print(f"\n✓ Vector store created successfully at: {db_path}")
        else:
            print("\n❌ Failed to create vector store")
            
        return db_path
        
    except Exception as e:
        print(f"\n❌ Error creating vector store: {e}")
        return None


def console_upload_main():
    """
    Main function for the console uploader.
    """
    print("\n" + "="*50)
    print("PDF to Vector Store Uploader")
    print("="*50)
    
    # Get project root directory
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    print("Project root directory:", PROJECT_ROOT)
    
    # Load settings
    settings_path = PROJECT_ROOT / "src/settings.json"
    file_handler = FileHandler()
    
    if settings_path.exists():
        settings = file_handler.read_data(file_path=str(settings_path))
        print("✓ Loaded settings from:", settings_path)
    else:
        print(f"⚠️ Settings file not found at {settings_path}. Using defaults.")
        settings = {
            "chunk size": 1024,
            "chunk overlap %": 20,
            "nr of workers": 4,
            "include tables": True,
            "include images": True,
            "embeddings name": "sentence-transformers/all-MiniLM-L6-v2",
            "database directory path": "pdf--faiss-databases"
        }
    
    # Get user input for file directory or use default
    print("\nEnter directory containing PDF files to process")
    print(f"(Press Enter to use default: {PROJECT_ROOT / 'Data'}): ", end='')
    dir_input = input().strip()
    
    if dir_input:
        files_directory_path = dir_input
    else:
        files_directory_path = PROJECT_ROOT / "Data"
        # Create directory if it doesn't exist
        if not os.path.exists(files_directory_path):
            os.makedirs(files_directory_path)
            print(f"Created directory: {files_directory_path}")
    
    # Get user input for vector store name
    print("\nEnter a name for the vector store (e.g., 'project_docs'): ", end='')
    store_name = input().strip()
    
    if not store_name:
        store_name = f"vectorstore_{datetime.datetime.now().strftime('%Y%m%d')}"
        print(f"Using default name: {store_name}")
    
    # Get user input for category
    print("\nEnter a category for organizing vector stores")
    print("(Press Enter to use default: 'default'): ", end='')
    category = input().strip() or "default"
    
    # Get PDF files - this already returns UploadedFileMimic objects
    uploaded_files = file_handler.get_documents_from_directory(files_directory_path)
    
    if not uploaded_files:
        print(f"\n❌ No PDF files found in {files_directory_path}")
        return
    
    print(f"\nFound {len(uploaded_files)} files to process")
    
    # Create vector store
    db_path = process_and_create_vectorstore(uploaded_files, settings, store_name, category)
    
    if db_path:
        print("\nVector store path (use this with console_retriever.py):")
        print(f"{db_path}")
    
    print("\n" + "="*50)
    print("Process completed!")
    print("="*50)


if __name__ == "__main__":
    print("Starting console uploader...")
    VenvManager.activate_venv()
    console_upload_main()
    print("Console uploader completed.")
