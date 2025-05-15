from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import CompositeElement, Image as DocImage
import base64

def extract_images_as_base64(pdf_path):
    chunks = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        extract_images=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
        infer_table_structure=False,
    )

    image_b64s = []

    for el in chunks:
        if isinstance(el, CompositeElement):
            for sub_el in getattr(el.metadata, "orig_elements", []):
                if isinstance(sub_el, DocImage):
                    image_b64 = getattr(sub_el.metadata, "image_base64", None)
                    if image_b64:
                        image_b64s.append(image_b64)

    print(f"✓ Geëxtraheerde afbeeldingen: {len(image_b64s)}")
    return image_b64s


from transformers import CLIPProcessor, CLIPModel
from PIL import Image as PILImage
from langchain.docstore.document import Document
from io import BytesIO
import torch
import base64

def embed_images_with_clip(image_b64s, model, processor):
    docs = []
    embeddings = []

    for i, b64 in enumerate(image_b64s):
        try:
            img_data = base64.b64decode(b64)
            image = PILImage.open(BytesIO(img_data)).convert("RGB")

            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                embedding = model.get_image_features(**inputs).squeeze().numpy()

            embeddings.append(embedding)
            docs.append(Document(page_content="", metadata={"image_index": i, "image_base64": b64}))
        except Exception as e:
            print(f"✗ Fout bij embedding afbeelding {i}: {e}")

    return embeddings, docs


from src.core.VectorStoreManager import VectorStoreManager

# Setup
pdf_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"
save_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\image_vectorstore"
clip_model_name = "openai/clip-vit-base-patch32"

# Initialiseer model
clip_model = CLIPModel.from_pretrained(clip_model_name)
clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
manager = VectorStoreManager()

# Extract + embed
b64_images = extract_images_as_base64(pdf_path)
embeddings, documents = embed_images_with_clip(b64_images, clip_model, clip_processor)

# Maak vectorstore
if embeddings:
    vectorstore = manager.create_vectorstore_from_embeddings(embeddings, documents)
    vectorstore.save_local(save_path)
    print("✓ Vectorstore opgeslagen.")
else:
    print("✗ Geen embeddings gemaakt.")
