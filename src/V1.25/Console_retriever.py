# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 13:17:02 2025

@author: JasperV
"""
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

from FileHandler import FileHandler
from VectorStoreManager import VectorStoreManager
from DocumentProcessor import DocumentProcessor
import warnings

# Suppress warningshoe 
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core.vectorstores")
warnings.filterwarnings("ignore", message="No relevant docs were retrieved.*", category=UserWarning)

if __name__ == "__main__":
    # Initialize components
    folder_path = "D:\\Datascience\\Chatbot\\Code\\HVA\\pdf--faiss-databases\\Test\\(1 of 1)save_as___24-02-2025___sentence-transformersSLASHall-MiniLM-L6-v2"
    file_handler = FileHandler()
    settings = file_handler.read_data(file_path="settings.json")
    vectorstoremanager = VectorStoreManager(settings)
    vectorstore = vectorstoremanager.load_vector_db(folder_path=folder_path, 
                                                  embeddings_model=settings["embeddings name"])
    
    retriever = vectorstore.as_retriever(
        search_type=settings["retriever search type"],
        search_kwargs={
            "k": settings["retriever k value"],
            'score_threshold': settings["retriever score threshold"]
        }
    )

    # Add query history list to preserve results
    query_history = []
    
    
    # Interactive console loop
    try:
        while True:
            print("\nEnter your question (or 'exit' to quit): ", end='', flush=True)
            user_input = input().strip()
            
            if user_input.lower() == 'exit':
                break

            if user_input:
                # Store results in both variable and history
                translated_query = DocumentProcessor.translate_nl_to_en(user_input)
                print("user query: " + translated_query)
                found_information = retriever.invoke(translated_query)
                query_history.append((user_input, found_information))
                # Convert to serializable format
                serializable_history = []
                for query, results in query_history:
                    serializable_history.append({
                        "query": query,
                        "results": [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in results]
                    })
                # Immediate feedback
                print(f"\nFound {len(found_information)} relevant documents:")
                for i, doc in enumerate(found_information, 1):
                    print(f"{i}. {doc.page_content}...")

    except KeyboardInterrupt:
        print("\nExiting...")

    # After loop ends, variables remain accessible
    print("\nQuery history and variables remain available in the debugger.")
  