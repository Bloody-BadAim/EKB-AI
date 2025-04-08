
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 13:17:02 2025

@author: JasperV
"""
import sys
import os

# Zorg ervoor dat Python de projectmap correct herkent
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.VenvManager import VenvManager
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager
from src.services.DocumentProcessor import DocumentProcessor
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core.vectorstores")
warnings.filterwarnings("ignore", message="No relevant docs were retrieved.*", category=UserWarning)

def load_settings():
    """
    Loads the settings from the specified file.

    Args:
        file_path (str): The path to the settings file.

    Returns:
        dict: The settings data from the JSON file.
    """
    settings_path = os.path.join(PROJECT_ROOT, "src", "settings.json")
    print("Instellingen bestand wordt gezocht op:", settings_path)

    file_handler = FileHandler()
    return file_handler.read_data(file_path=settings_path)


def initialize_vectorstore(folder_path, settings):
    """
    Initializes the vector store using the provided folder path and settings.

    Args:
        folder_path (str): The path where the vector store is located.
        settings (dict): The settings used to configure the vector store.

    Returns:
        retriever: The retriever object used to query the vector store.
    """
    vectorstoremanager = VectorStoreManager(settings)
    vectorstore = vectorstoremanager.load_vector_db(
        folder_path=folder_path,
        embeddings_model=settings["embeddings name"]
    )

    return vectorstore.as_retriever(
        search_type=settings["retriever search type"],
        search_kwargs={
            "k": settings["retriever k value"],
            'score_threshold': settings["retriever score threshold"]
        }
    )


def translate_and_retrieve(query, retriever):
    """
    Translates the query to English and retrieves relevant documents from the vector store.

    Args:
        query (str): The user's query to be processed.
        retriever: The retriever used to fetch relevant documents.

    Returns:
        list: A list of relevant documents retrieved from the vector store.
    """
    translated_query = DocumentProcessor.translate_nl_to_en(query)
    print("user query: " + translated_query)

    return retriever.invoke(translated_query)


def update_query_history(query_history, user_input, found_information):
    """
    Updates the query history with the user's query and retrieved information.

    Args:
        query_history (list): The list that stores the query history.
        user_input (str): The original user query.
        found_information (list): The list of documents found for the query.

    Returns:
        list: The updated query history.
    """
    query_history.append((user_input, found_information))
    return query_history


def serialize_query_history(query_history):
    """
    Serializes the query history into a format suitable for storage or further processing.

    Args:
        query_history (list): The list containing the query history.

    Returns:
        list: A list of dictionaries representing the query history in serializable format.
    """
    serializable_history = []
    for query, results in query_history:
        serializable_history.append({
            "query": query,
            "results": [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in results]
        })

    return serializable_history


def handle_query_loop(folder_path, settings):
    """
    Handles the interactive loop where the user can enter queries and retrieve information.

    Args:
        folder_path (str): The path where the vector store is located.
        settings (dict): The settings used to configure the retriever.
    """
    retriever = initialize_vectorstore(folder_path, settings)
    query_history = []

    try:
        while True:
            print("\nEnter your question (or 'exit' to quit): ", end='', flush=True)
            user_input = input().strip()

            if user_input.lower() == 'exit':
                break

            if user_input:
                found_information = translate_and_retrieve(user_input, retriever)
                query_history = update_query_history(query_history, user_input, found_information)
                serializable_history = serialize_query_history(query_history)

                print(f"\nFound {len(found_information)} relevant documents:")
                for i, doc in enumerate(found_information, 1):
                    print(f"{i}. {doc.page_content}...")

    except KeyboardInterrupt:
        print("\nExiting...")

    print("\nQuery history and variables remain available in the debugger.")


if __name__ == "__main__":
    VenvManager.activate_venv()
    PROJECT_ROOT = os.path.abspath(os.path.join(__file__, "../../.."))

    # Construct the correct folder path
    folder_path = os.path.join(
        PROJECT_ROOT, "pdf--faiss-databases", "Test", "(1 of 1)save_as___24-02-2025___sentence-transformersSLASHall-MiniLM-L6-v2"
    )
    settings = load_settings()
    handle_query_loop(folder_path, settings)
