from src.core.VectorStoreManager import VectorStoreManager
from transformers import CLIPProcessor, CLIPModel
from PIL import Image as PILImage
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Image as DocImage
from IPython.display import display
import os
import base64
from io import BytesIO
import torch
import pdfplumber

# Settings
settings = {
    "embeddings model files": "D:\\Datascience\\Chatbot\\Models\\embeddings_models",
    "database directory path": "D:\\Datascience\\Chatbot\\Code\\pdf--faiss-databases",
    "embeddings name": "openai/clip-vit-base-patch32",
    "nr of workers": 1,
}

# Initialiseer manager en CLIP-model
manager = VectorStoreManager(settings=settings)
clip_model = CLIPModel.from_pretrained(settings["embeddings name"])
clip_processor = CLIPProcessor.from_pretrained(settings["embeddings name"])

# Functie om afbeeldingen uit een PDF te extraheren met Unstructured
def extract_images_from_pdf(pdf_path):
    """
    Extract images from a PDF file using the Unstructured library.
    """
    chunks = partition_pdf(
        filename=pdf_path,
        extract_images=True,
        infer_table_structure=False,
        strategy="hi_res",
    )

    images = [chunk for chunk in chunks if isinstance(chunk, DocImage)]
    print(f"Extracted {len(images)} images from PDF.")
    return images

# Functie om afbeeldingen uit een PDF te extraheren met pdfplumber
def extract_images_with_pdfplumber(pdf_path):
    """
    Extract images from a PDF file using pdfplumber.
    """
    images = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages):
                if page.images:
                    for img in page.images:
                        print(f"Extracting image from page {page_number + 1}: {img}")
                        x0, y0, x1, y1 = img["x0"], img["y0"], img["x1"], img["y1"]
                        cropped_image = page.within_bbox((x0, y0, x1, y1)).to_image()
                        images.append(cropped_image.original)
        print(f"Extracted {len(images)} images from PDF using pdfplumber.")
    except Exception as e:
        print(f"Error extracting images with pdfplumber: {e}")
    return images

# Functie om afbeelding naar Base64 te converteren
def image_to_base64(image):
    """
    Convert a PIL Image to a Base64 string.
    """
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# PDF-bestandspad
pdf_path = r"c:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"

# Extract afbeeldingen uit de PDF
extracted_images = extract_images_from_pdf(pdf_path)

# Als Unstructured geen afbeeldingen vindt, gebruik pdfplumber als fallback
if not extracted_images:
    print("No images extracted with Unstructured. Falling back to pdfplumber.")
    extracted_images = extract_images_with_pdfplumber(pdf_path)

# Embed images in vectorstore
embeddings = []
metadata = []

for i, doc_image in enumerate(extracted_images):
    try:
        if not hasattr(doc_image, "image") or doc_image.image is None:
            print(f"Image {i} has no valid image data. Skipping.")
            continue

        image = doc_image.image.convert("RGB")
        image_base64 = image_to_base64(image)

        # Verwerk afbeelding met CLIP-processor
        inputs = clip_processor(images=image, return_tensors="pt")

        with torch.no_grad():
            image_embedding = clip_model.get_image_features(**inputs).squeeze().numpy()

        embeddings.append(image_embedding)
        metadata.append({"image_index": i, "image_base64": image_base64, "id": f"Image {i + 1}"})

    except Exception as e:
        print(f"Failed to process image {i}: {e}")

# Controleer of embeddings zijn gemaakt
if embeddings:
    # Maak een vectorstore aan
    image_vectorstore = manager.create_vectorstore_from_chunks(embeddings, metadata)

    # Vectorstore opslaan
    save_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\image_vectorstore"
    image_vectorstore.save_local(save_path)
    print(f"Image vector store saved at: {save_path}")

    # Vectorstore opnieuw laden
    loaded_vectorstore = manager.load_vector_db(save_path, embeddings_model=settings["embeddings name"])

    # Decodeer en toon opgeslagen afbeeldingen
    for i, doc in enumerate(loaded_vectorstore.docstore._dict.values()):
        print(f"Content for Image {i + 1}:")
        image_data = base64.b64decode(doc.metadata["image_base64"])
        img = PILImage.open(BytesIO(image_data))
        display(img)
else:
    print("No embeddings were created. Image embedding failed.")