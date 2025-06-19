import sys
import os
from pathlib import Path
from io import BytesIO
import datetime
import torch
# Voeg de projectroot toe aan sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.VenvManager import VenvManager
from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.FileHandler import FileHandler
from src.core.VectorStoreManager import VectorStoreManager
from src.core.VectorStoreManager import CLIPEmbeddingsWrapper
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from PIL import Image as PILImage
import base64
import logging

logger = logging.getLogger(__name__)

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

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
        logger.exception("Exception in image_base64_to_embedding")
        print(f"Error creating embedding: {e}")
        return None

def truncate_context(text, max_tokens=75):
    tokens = clip_tokenizer.encode(text, add_special_tokens=False)
    tokens = tokens[:max_tokens]
    truncated_text = clip_tokenizer.decode(tokens)
    # Controleer na decoderen of het niet alsnog te lang is
    final_tokens = clip_tokenizer.encode(truncated_text, add_special_tokens=False)
    if len(final_tokens) > max_tokens:
        final_tokens = final_tokens[:max_tokens]
        truncated_text = clip_tokenizer.decode(final_tokens)
    return truncated_text


def process_and_store_images_from_pdf(pdf_path, settings, page_texts):
    try:
        processor = DocumentProcessor(settings)
        extracted_images = processor.extract_images(pdf_path)
        if not extracted_images:
            print("No images extracted.")
            return

        from langchain_community.vectorstores import FAISS
        from langchain.schema import Document
        import os

        docs = []
        embeddings = []
        for i, image_info in enumerate(extracted_images):
            image_base64 = getattr(image_info.metadata, "image_base64", "")
            if not image_base64:
                continue
            page_number = getattr(image_info.metadata, "page_number", None)
            context_text = page_texts.get(page_number, "")
            context_text = truncate_context(context_text, 75)
            embedding = image_base64_to_embedding(image_base64)
            if embedding is not None:
                doc = Document(
                    page_content=context_text,
                    metadata={
                        "page_number": page_number,
                        "file_name": getattr(image_info.metadata, "file_name", os.path.basename(pdf_path)),
                        "image_base64": image_base64
                    }
                )
                docs.append(doc)
                embeddings.append(embedding)
        if docs and embeddings:
            embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
            faiss_save_path = f"{os.path.splitext(os.path.basename(pdf_path))[0]}_faiss_image_index"
            vectorstore = FAISS.from_documents(docs, embedding_wrapper)
            vectorstore.save_local(faiss_save_path)
            print(f"FAISS image vectorstore opgeslagen in: {faiss_save_path}")
    except Exception as e:
        logger.exception("Exception in process_and_store_images_from_pdf")
        print(f"Error processing and storing images: {e}")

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
    try:
        document_processor = DocumentProcessor(settings)
        with open(pdf_path, 'rb') as pdf_file:
            print(f"Processing PDF: {pdf_file.name}")
            pdf_stream = BytesIO(pdf_file.read())
            return document_processor.process_pdf(pdf_stream, file_name=os.path.basename(pdf_path))
    except Exception as e:
        logger.exception("Exception in extract_pdf_information")
        return [], []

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


def create_chunks_from_text(settings, texts, single_file_path):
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
        texts,
        file_name=single_file_path,
        last_updated=datetime.datetime.strptime("30-11-1996", "%d-%m-%Y")
    )

def process_all_pdfs_in_directory():
    try:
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
            chunks = create_chunks_from_text(settings, texts, pdf_file)
            # Maak een mapping van paginanummer naar tekst
            page_texts = {}
            for chunk in chunks:
                page_number = chunk.metadata.get("page_number")
                if page_number is not None:
                    page_texts[page_number] = chunk.page_content
            # Verwerk en sla image-embeddings op
            print("\nProcessing and storing image embeddings...")
            process_and_store_images_from_pdf(pdf_file, settings, page_texts)
    except Exception as e:
        logger.exception("Exception in process_all_pdfs_in_directory")
        print(f"Critical error during PDF processing: {e}")

if __name__ == "__main__":
    try:
        VenvManager.activate_venv()
        process_all_pdfs_in_directory()
    except Exception as e:
        logger.exception("Exception in main")
        print(f"Critical error: {e}")