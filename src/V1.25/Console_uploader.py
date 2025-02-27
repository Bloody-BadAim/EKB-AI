import sys
import os
from pathlib import Path
import subprocess  # <-- Add this

# Define the path to your venv's Python executable
VENV_NAME = "myenv"
SCRIPT_DIR = Path(__file__).parent
VENV_PYTHON = SCRIPT_DIR.parent / VENV_NAME / "Scripts" / "python.exe"

# Check if the current Python is NOT the venv's Python
if not VENV_PYTHON.exists():
    print(f"Error: Virtual environment not found at {VENV_PYTHON}")
    sys.exit(1)
elif sys.executable != str(VENV_PYTHON):
    print(f"Switching to venv Python: {VENV_PYTHON}")
    # Use subprocess to avoid path syntax issues
    subprocess.call([str(VENV_PYTHON), str(Path(__file__))])
    sys.exit(0)

# -----------------------------------------------------------------
# Your normal code starts here (only runs if in the correct venv)
# -----------------------------------------------------------------
print("Success! Running in venv:", sys.executable)

import subprocess
import datetime

from DocumentProcessor import DocumentProcessor
from FileHandler import FileHandler
from VectorStoreManager import VectorStoreManager
from io import BytesIO

if __name__ == "__main__":
    toggle=0 #0 om vectorstore op te slaan en 1 is om de omgezette data alleen te zien

    home_dir = os.path.expanduser("~")

    # Construct the path to the Downloads folder
    files_directory_path = os.path.join(home_dir, "Downloads")
    #files_directory_path = r"C:\Users\Micha\Downloads"
    single_file_path = "src/pdf--faiss-databases/Test/(1 of 1)save_as___24-02-2025___sentence-transformersSLASHall-MiniLM-L6-v2/pdfs"
    users_file_path = 'users.json'

    file_handler = FileHandler()
    settings =  file_handler.read_data(file_path="settings.json")
    
    if toggle==0:
        vector_store_manager = VectorStoreManager(settings)
        # #ui_handler = UIHandler()
        files=file_handler.get_documents_from_directory(files_directory_path)
        # Create the new vector store
        vector_store_manager.create_new_saved_vectorstore(
            save_as='save_as',
            files=files,
            department='Test',
        )
    elif toggle==1:
        document_processor = DocumentProcessor(settings)
        with open(single_file_path, 'rb') as pdf_file:
            pdf_stream = BytesIO(pdf_file.read())
            tables, texts, excluded_table_of_contents = document_processor.extract_information_parallel(pdf_stream, max_pages=None)
        combined = document_processor.combine_text_and_tables(tables, texts, include_tables=False)
        combined_translated = document_processor.translate_nl_to_en(combined)
        chunks = document_processor.create_chunks_from_text(combined_translated, file_name=single_file_path, last_updated=datetime.datetime.strptime("30-11-1996", "%d-%m-%Y"))