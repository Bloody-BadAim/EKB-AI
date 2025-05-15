import os
import base64
from io import BytesIO
from PIL import Image as PILImage
import torch
from src.services.DocumentProcessor import DocumentProcessor

def image_to_base64(image):
    """
    Convert a PIL Image to a Base64 string.
    """
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# Initialiseer de DocumentProcessor
processor = DocumentProcessor()

# PDF-bestandspad
pdf_path = r"c:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"

# Controleer of het bestand bestaat
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

# Extract afbeeldingen met de DocumentProcessor
extracted_images = processor.extract_images(pdf_path)

if not extracted_images:
    print("No images extracted.")
else:
    print(f"Total extracted images: {len(extracted_images)}")

# Embed afbeeldingen
embeddings = []
documents = []

for i, image_info in enumerate(extracted_images):
    try:
        image_data = image_info["image_data"]
        if isinstance(image_data, bytes):
            image = PILImage.open(BytesIO(image_data)).convert("RGB")
        elif hasattr(image_data, "convert"):
            image = image_data.convert("RGB")
        else:
            print(f"Unsupported image format at index {i}. Skipping.")
            continue

        # Verwerk de afbeelding verder...
        image_base64 = image_to_base64(image)
        inputs = clip_processor(images=image, return_tensors="pt")

        with torch.no_grad():
            image_embedding = clip_model.get_image_features(**inputs).squeeze().numpy()

        embeddings.append(image_embedding)
        documents.append(
            {
                "page_content": "",
                "metadata": {
                    "image_index": i,
                    "image_base64": image_base64,
                    "id": f"Image {i + 1}",
                    **image_info.get("metadata", {}),
                },
            }
        )
    except Exception as e:
        print(f"Failed to process image {i}: {e}")

# Vectorstore aanmaken en opslaan
if embeddings:
    print(f"Number of embeddings: {len(embeddings)}")
    print(f"Metadata: {documents}")
    try:
        # Zorg ervoor dat `manager` en `clip_model` correct zijn geïnitialiseerd
        image_vectorstore = manager.create_vectorstore_from_chunks(documents, clip_model)
        if image_vectorstore:
            save_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\image_vectorstore"
            image_vectorstore.save_local(save_path)
            print(f"Image vector store saved at: {save_path}")
        else:
            print("Failed to create vectorstore.")
    except Exception as e:
        print(f"Error creating vectorstore from chunks: {e}")
else:
    print("No embeddings were created. Image embedding failed.")