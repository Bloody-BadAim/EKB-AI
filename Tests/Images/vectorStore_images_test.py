import os
import base64
from io import BytesIO
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage
import torch
from transformers import CLIPProcessor, CLIPModel
import faiss

from src.services.DocumentProcessor import DocumentProcessor


# ------------------ CLIP Initialisatie ------------------

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def image_base64_to_embedding(image_base64: str) -> Optional[np.ndarray]:
    """
    Zet een base64-gecodeerde afbeelding om naar een CLIP embedding.
    """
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


# ------------------ Afbeelding Opslaan ------------------

def save_base64_image(base64_str: str, output_path: str):
    try:
        image_data = base64.b64decode(base64_str)
        image = PILImage.open(BytesIO(image_data))
        image.save(output_path)
        print(f"Image saved at: {output_path}")
    except Exception as e:
        print(f"Failed to save image: {e}")


# ------------------ PDF Verwerking en Vector Store ------------------

def extract_process_and_embed_images(pdf_path: str, output_dir: str):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    os.makedirs(output_dir, exist_ok=True)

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

            print(f"Image {i} base64 preview: {image_base64[:100]}...")

            output_path = os.path.join(output_dir, f"image_{i + 1}.png")
            save_base64_image(image_base64, output_path)

            embedding = image_base64_to_embedding(image_base64)
            if embedding is not None:
                embeddings.append(embedding)
                metadatas.append({
                    "page_number": getattr(image_info.metadata, "page_number", None),
                    "file_name": getattr(image_info.metadata, "file_name", os.path.basename(pdf_path)),
                    "image_path": output_path
                })
                print(f"Added embedding for image {i}")

        except Exception as e:
            print(f"Failed to process image {i}: {e}")

    if embeddings:
        print(f"\nBuilding FAISS vector index with {len(embeddings)} embeddings...")
        dim = embeddings[0].shape[0]
        index = faiss.IndexFlatL2(dim)
        index.add(np.array(embeddings))

        # Voor testdoeleinden: zoek de eerste vector
        D, I = index.search(np.array([embeddings[0]]), k=3)
        print(f"\nVector search results for first image:")
        for j, idx in enumerate(I[0]):
            print(f" - Match {j+1}: Index {idx}, Distance {D[0][j]}, Metadata: {metadatas[idx]}")
    else:
        print("No valid embeddings were created.")


# ------------------ Main ------------------

if __name__ == "__main__":
    pdf_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"
    output_dir = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images"

    print("Start test...")
    try:
        extract_process_and_embed_images(pdf_path, output_dir)
    except Exception as e:
        print(f"Er ging iets fout: {e}")
    print("Test klaar.")
