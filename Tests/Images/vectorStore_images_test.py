import os
import base64
from io import BytesIO
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage
import torch
from transformers import CLIPProcessor, CLIPModel

from langchain.vectorstores import FAISS
from langchain.schema import Document
from src.core.VectorStoreManager import CLIPEmbeddingsWrapper
from src.services.DocumentProcessor import DocumentProcessor

# CLIP initialisatie
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def image_base64_to_embedding(image_base64: str) -> Optional[np.ndarray]:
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

def embed_images_from_pdf_chunks(pdf_path: str):
    processor = DocumentProcessor()
    extracted_images = processor.extract_images(pdf_path)

    if not extracted_images:
        print("No images extracted.")
        return

    print(f"Total extracted images: {len(extracted_images)}")

    embeddings = []
    metadatas = []

    for i, image_info in enumerate(extracted_images):
        try:
            image_base64 = getattr(image_info.metadata, "image_base64", "")
            if not image_base64:
                print(f"Image at index {i} has no valid base64 data.")
                continue

            embedding = image_base64_to_embedding(image_base64)
            if embedding is not None:
                embeddings.append(embedding)
                metadatas.append({
                    "page_number": getattr(image_info.metadata, "page_number", None),
                    "file_name": getattr(image_info.metadata, "file_name", os.path.basename(pdf_path)),
                })
                print(f"\nEmbedding voor afbeelding {i}:")
                print(embedding)
            else:
                print(f"Embedding kon niet gemaakt worden voor afbeelding {i}")

        except Exception as e:
            print(f"Failed to process image {i}: {e}")

    print(f"\nTotaal aantal embeddings: {len(embeddings)}")

def embed_images_from_pdf_chunks(pdf_path: str):
    processor = DocumentProcessor()
    extracted_images = processor.extract_images(pdf_path)

    if not extracted_images:
        print("No images extracted.")
        return

    print(f"Total extracted images: {len(extracted_images)}")

    embeddings = []
    docs = []

    for i, image_info in enumerate(extracted_images):
        try:
            image_base64 = getattr(image_info.metadata, "image_base64", "")
            if not image_base64:
                print(f"Image at index {i} has no valid base64 data.")
                continue

            embedding = image_base64_to_embedding(image_base64)
            if embedding is not None:
                doc = Document(
                    page_content=f"Image from page {getattr(image_info.metadata, 'page_number', 'unknown')}",
                    metadata={
                        "page_number": getattr(image_info.metadata, "page_number", None),
                        "file_name": getattr(image_info.metadata, "file_name", os.path.basename(pdf_path)),
                        "image_base64": image_base64  # hier bewaar je de afbeelding in metadata
                    }
                )
                docs.append(doc)
                embeddings.append(embedding)
            else:
                print(f"Embedding kon niet gemaakt worden voor afbeelding {i}")

        except Exception as e:
            print(f"Failed to process image {i}: {e}")

    print(f"\nTotaal aantal embeddings: {len(embeddings)}")

    if docs and embeddings:
        embedding_wrapper = CLIPEmbeddingsWrapper(clip_model, clip_processor)
        vectorstore = FAISS.from_documents(docs, embedding_wrapper)
        faiss_save_path = f"{os.path.splitext(os.path.basename(pdf_path))[0]}_faiss_index"
        vectorstore.save_local(faiss_save_path)
        print(f"FAISS vectorstore opgeslagen in: {faiss_save_path}")

        #  Nu terugladen en afbeeldingen opslaan
        output_folder = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images"
        os.makedirs(output_folder, exist_ok=True)

        loaded_vs = FAISS.load_local(faiss_save_path, embedding_wrapper, allow_dangerous_deserialization=True)
        print("\nMetadata van opnieuw geladen documenten:")

        for idx, doc in enumerate(vectorstore.docstore._dict.values()):
            print(f"Document {idx}: page_number={doc.metadata.get('page_number')}, file_name={doc.metadata.get('file_name')}")
            try:
                image_base64 = doc.metadata.get("image_base64", "")
                if not image_base64:
                    print(f"Geen base64 data gevonden bij document {idx}")
                    continue
                if image_base64.startswith("data:image"):
                    image_base64 = image_base64.split(",")[1]

                image_data = base64.b64decode(image_base64)
                image = PILImage.open(BytesIO(image_data)).convert("RGB")

                filename = f"image_{idx + 1}_page_{doc.metadata.get('page_number', 'unknown')}.png"
                save_path = os.path.join(output_folder, filename)
                image.save(save_path)
                print(f"Afbeelding opgeslagen: {save_path}")
            except Exception as e:
                print(f"Fout bij opslaan afbeelding {idx}: {e}")
    else:
        print("Geen geldige documenten om in vectorstore op te slaan.")


if __name__ == "__main__":
    pdf_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"
    print("Start met embedden van afbeeldingen en opslaan in vectorstore...")
    embed_images_from_pdf_chunks(pdf_path)
    print("Klaar.")
