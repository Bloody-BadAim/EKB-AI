# -*- coding: utf-8 -*-
"""
Console retriever voor PDF-vectorstore met image support.

- Zoekt relevante tekst-chunks op basis van gebruikersvraag.
- Haalt automatisch bestandsnaam en pagina('s) uit de resultaten.
- Toont direct relevante afbeeldingen uit de image-indexen op basis van file_name en page_number(s).

@author: JasperV
"""

import os
import re
import base64
import warnings
from io import BytesIO
from PIL import Image as PILImage
import shutil
import logging

from src.utils.VenvManager import VenvManager
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager
from src.services.DocumentProcessor import DocumentProcessor

# Suppress warnings van langchain
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core.vectorstores")
warnings.filterwarnings("ignore", message="No relevant docs were retrieved.*", category=UserWarning)

logger = logging.getLogger(__name__)

def load_settings(file_path=None):
    """
    Loads the settings from the specified file.

    Args:
        file_path (str): The path to the settings file.

    Returns:
        dict: The settings data from the JSON file.
    """
    try:
        if file_path is None:
            # Gebruik het absolute pad naar settings.json in de src-map
            import os
            PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
            file_path = os.path.join(PROJECT_ROOT, "src", "settings.json")
        file_handler = FileHandler()
        return file_handler.read_data(file_path=file_path)
    except Exception as e:
        logger.exception("Exception in load_settings")
        return {}

def initialize_vectorstore(folder_path, settings):
    """
    Initializes the vector store using the provided folder path and settings.

    Args:
        folder_path (str): The path where the vector store is located.
        settings (dict): The settings used to configure the vector store.

    Returns:
        retriever: The retriever object used to query the vector store.
    """
    try:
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
    except Exception as e:
        logger.exception("Exception in initialize_vectorstore")
        raise

def translate_and_retrieve(query, retriever):
    """
    Translates the query to English and retrieves relevant documents from the vector store.

    Args:
        query (str): The user's query to be processed.
        retriever: The retriever used to fetch relevant documents.

    Returns:
        list: A list of relevant documents retrieved from the vector store.
    """
    try:
        translated_query = DocumentProcessor.translate_nl_to_en(query)
        print("user query: " + translated_query)

        return retriever.invoke(translated_query)
    except Exception as e:
        logger.exception("Exception in translate_and_retrieve")
        return []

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


def extract_page_and_file(doc):
    """
    Haalt page_number en file_name uit metadata of uit de page_content (fallback).

    Args:
        doc: Het document waarvan de pagina- en bestandsnaam moeten worden geëxtraheerd.

    Returns:
        tuple: Een tuple met de pagina- en bestandsnaam.
    """
    page = doc.metadata.get("page_number")
    file_name = doc.metadata.get("file_name")
    if page is not None and file_name is not None:
        return page, file_name
    # Fallback: parse uit page_content
    name_match = re.search(r"Name of document: (.+)", doc.page_content)
    page_match = re.search(r"Page numbers?: ([\d\- ]+)", doc.page_content)
    file_name = name_match.group(1) if name_match else "onbekend"
    page = page_match.group(1) if page_match else "onbekend"
    return page, file_name

def is_large_enough_image(pil_img, min_size=150):
    """
    Geeft True terug als de afbeelding minstens min_size x min_size pixels is.

    Args:
        pil_img: De PIL afbeelding die moet worden gecontroleerd.
        min_size (int): De minimale grootte in pixels.

    Returns:
        bool: True als de afbeelding groot genoeg is, anders False.
    """
    width, height = pil_img.size
    return width >= min_size and height >= min_size

def show_first_image_and_converted(file_name, page_numbers, project_root):
    """
    Zoek en toon de eerste afbeelding op de opgegeven pagina('s) uit de image-indexen.
    Alleen afbeeldingen >= 150x150 pixels worden getoond.

    Args:
        file_name (str): De naam van het bestand waarvan de afbeelding moet worden weergegeven.
        page_numbers (list): Lijst van paginanummers waarop de afbeelding moet worden gezocht.
        project_root (str): Het projectrootpad voor het zoeken naar afbeeldingsindexen.
    """
    from langchain_community.vectorstores import FAISS
    from src.core.VectorStoreManager import CLIPEmbeddingsWrapper
    from transformers import CLIPProcessor, CLIPModel

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)

    # Zorg dat page_numbers altijd een lijst is
    if isinstance(page_numbers, int):
        page_numbers = [page_numbers]

    # Vind alle indexen
    def find_all_image_indexes(project_root):
        index_paths = []
        for root, dirs, files in os.walk(project_root):
            for d in dirs:
                if "faiss_image_index" in d:
                    index_paths.append(os.path.join(root, d))
        return index_paths

    found = False
    for index_path in find_all_image_indexes(project_root):
        vectorstore = FAISS.load_local(index_path, embedding_wrapper, allow_dangerous_deserialization=True)
        for doc in getattr(vectorstore.docstore, "_dict", {}).values():
            meta = getattr(doc, "metadata", {})
            doc_file = meta.get("file_name")
            doc_page = meta.get("page_number")
            try:
                if (
                    doc_file
                    and os.path.basename(doc_file) == os.path.basename(file_name)
                    and int(doc_page) in page_numbers
                ):
                    img_b64 = meta.get("image_base64")
                    if img_b64:
                        if img_b64.startswith("data:image"):
                            img_b64 = img_b64.split(",")[1]
                        img_data = base64.b64decode(img_b64)
                        pil_img = PILImage.open(BytesIO(img_data))
                        if is_large_enough_image(pil_img, min_size=150):
                            print(f"Originele afbeelding (pagina {doc_page}):")
                            try:
                                from IPython.display import display
                                display(pil_img)
                            except ImportError:
                                pil_img.show()
                            found = True
                            return  # Stop na de eerste geschikte afbeelding
                        else:
                            print(f"Afbeelding op pagina {doc_page} overgeslagen (te klein: {pil_img.size[0]}x{pil_img.size[1]})")
            except Exception as e:
                print(f"Fout bij tonen afbeelding: {e}")
    if not found:
        print("Geen geschikte afbeelding gevonden op de opgegeven pagina('s).")

def parse_page_numbers(page_number_meta):
    """
    Zet een page_number metadata (int, str '18', str '18-22', str '18 - 22', lijst) om naar een lijst van ints.

    Args:
        page_number_meta: De page_number metadata die moet worden omgezet.

    Returns:
        list: Een lijst van gehele getallen die de paginanummers vertegenwoordigen.
    """
    if isinstance(page_number_meta, int):
        return [page_number_meta]
    if isinstance(page_number_meta, list):
        result = []
        for item in page_number_meta:
            result.extend(parse_page_numbers(item))
        return result
    if isinstance(page_number_meta, str):
        s = page_number_meta.replace(" ", "")
        if "-" in s:
            try:
                start, end = s.split("-")
                return list(range(int(start), int(end) + 1))
            except Exception:
                return []
        else:
            try:
                return [int(s)]
            except Exception:
                return []
    return []

def is_image_large_enough_and_save(img_data, file_name, page_number, output_path, min_size=150):
    """
    Controleert of de afbeelding groot genoeg is en slaat deze op als dat zo is.

    Args:
        img_data: De afbeeldingsgegevens (in bytes) die moeten worden opgeslagen.
        file_name (str): De naam van het bestand waarin de afbeelding moet worden opgeslagen.
        page_number (int): Het paginanummer, gebruikt in de bestandsnaam.
        output_path (str): Het pad naar de map waarin de afbeelding moet worden opgeslagen.
        min_size (int): De minimale grootte in pixels (breedte of hoogte).

    Returns:
        bool: True als de afbeelding is opgeslagen, anders False.
    """
    try:
        pil_img = PILImage.open(BytesIO(img_data))
        if is_large_enough_image(pil_img, min_size=min_size):
            # Sla afbeelding op
            save_name = f"{os.path.splitext(os.path.basename(file_name))[0]}_page_{page_number}.png"
            save_path = os.path.join(output_path, save_name)
            pil_img.save(save_path)
            print(f"Afbeelding opgeslagen: {save_path}")
            return True
        else:
            print(f"Afbeelding op pagina {page_number} overgeslagen (te klein: {pil_img.size[0]}x{pil_img.size[1]})")
    except Exception as e:
        print(f"Fout bij verwerken afbeelding: {e}")
    return False

def save_relevant_images(file_name, page_numbers, project_root, output_dir="relevante_images"):
    """
    Zoek alle images in de image-indexen die overeenkomen met file_name en page_numbers,
    en sla ze op in een mapje met unieke bestandsnamen.
    """
    from langchain_community.vectorstores import FAISS
    from src.core.VectorStoreManager import CLIPEmbeddingsWrapper
    from transformers import CLIPProcessor, CLIPModel

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)

    if isinstance(page_numbers, int):
        page_numbers = [page_numbers]

    def find_all_image_indexes(project_root):
        index_paths = []
        for root, dirs, files in os.walk(project_root):
            for d in dirs:
                if "faiss_image_index" in d:
                    index_paths.append(os.path.join(root, d))
        return index_paths

    output_path = os.path.join(project_root, output_dir)
    os.makedirs(output_path, exist_ok=True)

    found_any = False
    # Houd bij hoeveel images per pagina
    image_counter = {}

    for index_path in find_all_image_indexes(project_root):
        vectorstore = FAISS.load_local(index_path, embedding_wrapper, allow_dangerous_deserialization=True)
        for doc in getattr(vectorstore.docstore, "_dict", {}).values():
            meta = getattr(doc, "metadata", {})
            doc_file = meta.get("file_name")
            doc_page = meta.get("page_number")
            try:
                if (
                    doc_file
                    and os.path.basename(doc_file) == os.path.basename(file_name)
                    and int(doc_page) in page_numbers
                ):
                    img_b64 = meta.get("image_base64")
                    if img_b64:
                        if img_b64.startswith("data:image"):
                            img_b64 = img_b64.split(",")[1]
                        img_data = base64.b64decode(img_b64)
                        pil_img = PILImage.open(BytesIO(img_data))
                        if is_large_enough_image(pil_img, min_size=150):
                            # Unieke index per pagina
                            key = (os.path.splitext(os.path.basename(doc_file))[0], doc_page)
                            image_counter[key] = image_counter.get(key, 0) + 1
                            idx = image_counter[key]
                            save_name = f"{key[0]}_page_{doc_page}_{idx}.png"
                            save_path = os.path.join(output_path, save_name)
                            pil_img.save(save_path)
                            print(f"Afbeelding opgeslagen: {save_path}")
                            found_any = True
                        else:
                            print(f"Afbeelding op pagina {doc_page} overgeslagen (te klein: {pil_img.size[0]}x{pil_img.size[1]})")
            except Exception as e:
                print(f"Fout bij verwerken afbeelding: {e}")
    if not found_any:
        print("Geen geschikte afbeeldingen gevonden op de opgegeven pagina('s).")

def clear_relevant_images_folder(project_root, output_dir="relevante_images"):
    """
    Leegt de relevante_images map in het project root.
    """
    output_path = os.path.join(project_root, output_dir)
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    os.makedirs(output_path, exist_ok=True)

def handle_query_loop(folder_path, settings):
    """
    Interactieve loop voor gebruikersvragen en tonen van relevante tekst en images.
    Leegt de relevante_images map bij elke nieuwe vraag.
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
                PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
                # Leeg de relevante_images map
                clear_relevant_images_folder(PROJECT_ROOT)

                try:
                    found_information = translate_and_retrieve(user_input, retriever)
                    query_history = update_query_history(query_history, user_input, found_information)
                    serializable_history = serialize_query_history(query_history)

                    print(f"\nFound {len(found_information)} relevant documents:")
                    for i, doc in enumerate(found_information, 1):
                        page, file_name = extract_page_and_file(doc)
                        print(f"{i}. {doc.page_content}...")
                        print(f"   (pagina: {page}, bestand: {file_name})")
                        print(file_name, page)

                        # Download relevante images
                        page_numbers = parse_page_numbers(page)
                        save_relevant_images(
                            file_name,
                            page_numbers,
                            PROJECT_ROOT
                        )
                except Exception as e:
                    logger.exception("Exception during query handling")
                    print(f"Fout tijdens verwerken van de vraag: {e}")
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        logger.exception("Exception in handle_query_loop")
        print(f"Critical error in query loop: {e}")

    print("\nQuery history and variables remain available in the debugger.")

if __name__ == "__main__":
    try:
        VenvManager.activate_venv()
        PROJECT_ROOT = os.path.abspath(os.path.join(__file__, "../../.."))
        folder_path = os.path.join(
            PROJECT_ROOT, "pdf--faiss-databases", "Test", "(1 of 1)save_as___24-02-2025___sentence-transformersSLASHall-MiniLM-L6-v2"
        )
        settings = load_settings()
        handle_query_loop(folder_path, settings)
    except Exception as e:
        logger.exception("Exception in main")
        print(f"Critical error: {e}")