# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 13:17:02 2025

@author: JasperV
"""

import sys
import os
from io import BytesIO
import base64
import warnings

from PIL import Image as PILImage
from transformers import CLIPProcessor, CLIPModel
from langchain_community.vectorstores import FAISS

from src.utils.VenvManager import VenvManager
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager, CLIPEmbeddingsWrapper
from src.services.DocumentProcessor import DocumentProcessor


import torch  # <-- voeg deze import toe als je torch gebruikt

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core.vectorstores")
warnings.filterwarnings("ignore", message="No relevant docs were retrieved.*", category=UserWarning)

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_tokenizer = clip_processor.tokenizer

def load_settings(file_path="./settings.json"):
    """
    Loads the settings from the specified file.

    Args:
        file_path (str): The path to the settings file.

    Returns:
        dict: The settings data from the JSON file.
    """
    file_handler = FileHandler()
    return file_handler.read_data(file_path=file_path)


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


def image_base64_to_embedding(image_base64: str):
    try:
        if image_base64.startswith("data:image"):
            image_base64 = image_base64.split(",")[1]
        image_data = base64.b64decode(image_base64)
        image = PILImage.open(BytesIO(image_data)).convert("RGB")
        inputs = clip_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
        embedding = image_features[0].cpu().numpy().astype("float32")
        return embedding
    except Exception as e:
        print(f"Error creating embedding: {e}")
        return None


def save_base64_image_to_file(image_base64, output_folder, file_name_hint):
    """Decode base64 image and save to output_folder, return saved path."""
    if image_base64.startswith("data:image"):
        image_base64 = image_base64.split(",")[1]
    image_data = base64.b64decode(image_base64)
    image = PILImage.open(BytesIO(image_data)).convert("RGB")
    os.makedirs(output_folder, exist_ok=True)
    file_path = os.path.join(output_folder, file_name_hint)
    image.save(file_path)
    return file_path


def search_image_in_vectorstore(image_base64, faiss_image_index_path):
    from langchain_community.vectorstores import FAISS
    embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
    vectorstore = FAISS.load_local(faiss_image_index_path, embedding_wrapper, allow_dangerous_deserialization=True)
    embedding = image_base64_to_embedding(image_base64)
    if embedding is None:
        print("Kon geen embedding maken van de afbeelding.")
        return []
    results = vectorstore.similarity_search_by_vector(embedding, k=3)
    return results


def find_all_image_indexes(project_root):
    """Zoek alle FAISS-image-indexen in de projectmap."""
    indexes = []
    for fname in os.listdir(project_root):
        if fname.endswith("_faiss_image_index"):
            index_path = os.path.join(project_root, fname)
            if os.path.isfile(os.path.join(index_path, "index.faiss")):
                indexes.append(index_path)
    return indexes


def find_best_image_for_query(user_input, clip_model, clip_processor, PROJECT_ROOT):
    best_score = None
    best_doc = None
    best_index = None

    for index_path in find_all_image_indexes(PROJECT_ROOT):
        embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
        vectorstore = FAISS.load_local(index_path, embedding_wrapper, allow_dangerous_deserialization=True)
        results = vectorstore.similarity_search_with_score(user_input, k=1)
        if results:
            doc, score = results[0]
            if (best_score is None) or (score < best_score):
                best_score = score
                best_doc = doc
                best_index = index_path
    return best_doc, best_index, best_score

def truncate_context(text, max_tokens=75):
    tokens = clip_tokenizer.encode(text, add_special_tokens=False)
    tokens = tokens[:max_tokens]
    return clip_tokenizer.decode(tokens)

def find_best_image_for_chunk(chunk_text, clip_model, clip_processor, PROJECT_ROOT, threshold=0.3):
    chunk_text = truncate_context(chunk_text, 75)
    best_score = None
    best_doc = None
    best_index = None

    for index_path in find_all_image_indexes(PROJECT_ROOT):
        embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
        vectorstore = FAISS.load_local(index_path, embedding_wrapper, allow_dangerous_deserialization=True)
        results = vectorstore.similarity_search_with_score(chunk_text, k=1)
        if results:
            doc, score = results[0]
            if (best_score is None or score < best_score) and score > threshold:
                best_score = score
                best_doc = doc
                best_index = index_path
    if best_doc is not None and best_score is not None and best_score > threshold:
        return best_doc, best_index, best_score
    return None, None, None


def find_image_by_page_number(page_number, PROJECT_ROOT):
    for index_path in find_all_image_indexes(PROJECT_ROOT):
        embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
        vectorstore = FAISS.load_local(index_path, embedding_wrapper, allow_dangerous_deserialization=True)
        # Zoek alle docs in deze index
        for doc in vectorstore.docstore._dict.values():
            if doc.metadata.get("page_number") == page_number:
                return doc, index_path
    return None, None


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
            print("\nEnter your question (or 'exit' to quit, or 'image:<base64>' for image search): ", end='', flush=True)
            user_input = input().strip()

            if user_input.lower() == 'exit':
                break

            if user_input.startswith("image:"):
                image_base64 = user_input[len("image:"):].strip()
                faiss_image_index_path = "AttentionIsAllYouNeed_faiss_image_index"  # Pas aan naar jouw indexnaam
                results = search_image_in_vectorstore(image_base64, faiss_image_index_path)
                output_folder = os.path.join(PROJECT_ROOT, "retrieved_images")
                print(f"\nFound {len(results)} similar images:")
                for i, doc in enumerate(results, 1):
                    meta = doc.metadata
                    file_name = meta.get('file_name', f'image_{i}.png')
                    image_b64 = meta.get('image_base64')
                    if image_b64:
                        save_name = f"retrieved_{i}_{os.path.basename(file_name)}"
                        save_path = save_base64_image_to_file(image_b64, output_folder, save_name)
                        print(f"Image gevonden: {save_name} opgeslagen op {save_path}")
                    else:
                        print(f"Image gevonden: {file_name} (geen base64 data in metadata)")
                continue

            if user_input:
                found_information = translate_and_retrieve(user_input, retriever)
                query_history = update_query_history(query_history, user_input, found_information)
                serializable_history = serialize_query_history(query_history)

                print(f"\nFound {len(found_information)} relevant documents:")

                if found_information:  # Alleen als er chunks zijn gevonden
                    for i, doc in enumerate(found_information, 1):
                        print(f"{i}. {doc.page_content}...")

                        # Zoek afbeelding op basis van paginanummer
                        page_number = doc.metadata.get("page_number")
                        best_img_doc, best_img_index = find_image_by_page_number(page_number, PROJECT_ROOT)
                        if best_img_doc:
                            image_b64 = best_img_doc.metadata.get("image_base64")
                            if image_b64:
                                output_folder = os.path.join(PROJECT_ROOT, "retrieved_images")
                                save_name = f"chunk_{i}_image_{best_img_doc.metadata.get('file_name', 'image')}.png"
                                save_path = save_base64_image_to_file(image_b64, output_folder, save_name)
                                print(f"  -> Afbeelding van pagina {page_number} opgeslagen als: {save_path}")
                        else:
                            print(f"  -> Geen afbeelding gevonden op pagina {page_number}")

                else:
                    print("Geen relevante tekst-chunks gevonden, dus geen afbeeldingen opgeslagen.")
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
    settings_path = os.path.join(PROJECT_ROOT, "src", "settings.json")
    settings = load_settings(settings_path)
    handle_query_loop(folder_path, settings)
