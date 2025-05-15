import os
import base64
from io import BytesIO
from PIL import Image as PILImage
from src.services.DocumentProcessor import DocumentProcessor

def save_base64_image(base64_str, output_path):
    """
    Decode a Base64 string and save it as an image file.
    """
    try:
        image_data = base64.b64decode(base64_str)
        image = PILImage.open(BytesIO(image_data))
        image.save(output_path)
        print(f"Image saved at: {output_path}")
    except Exception as e:
        print(f"Failed to save image: {e}")

def extract_and_save_images_from_pdf(pdf_path: str, output_dir: str):
    """
    Extracts images from a PDF and saves them to a specified directory.
    Also prints base64 image strings.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    os.makedirs(output_dir, exist_ok=True)
    processor = DocumentProcessor()
    extracted_images = processor.extract_images(pdf_path)

    if not extracted_images:
        print("No images extracted.")
        return

    print(f"Total extracted images: {len(extracted_images)}")

    for i, image_info in enumerate(extracted_images):
        try:
            image_base64 = getattr(image_info.metadata, "image_base64", "")

            if not image_base64:
                print(f"Image at index {i} has no valid base64 data.")
                continue

            # Strip "data:image/png;base64," if present
            if image_base64.startswith("data:image"):
                image_base64 = image_base64.split(",")[1]

            # Debug: print first 100 characters of base64 string
            print(f"Image {i} base64 preview: {image_base64[:100]}...")

            output_path = os.path.join(output_dir, f"image_{i + 1}.png")
            save_base64_image(image_base64, output_path)

        except Exception as e:
            print(f"Failed to process image {i}: {e}")


if __name__ == "__main__":
    pdf_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\AttentionIsAllYouNeed.pdf"
    output_dir = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images"

    print("Start test...")
    try:
        extract_and_save_images_from_pdf(pdf_path, output_dir)
    except Exception as e:
        print(f"Er ging iets fout: {e}")
    print("Test klaar.")