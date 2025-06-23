import base64
from io import BytesIO
from typing import List, Tuple
from PIL import Image as PILImage, ImageStat
import numpy as np
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import CompositeElement, Image as DocImage

# Extracts images from a PDF file using unstructured's partitioning
# and returns a list of DocImage objects.
# Each image is converted to a base64 string for easy storage or transmission.
def extract_images_from_pdf(pdf_path: str) -> List[DocImage]:
    """Extract images from a PDF using unstructured's partitioning."""
    images = []
    try:
        chunks = partition_pdf(
            filename=pdf_path,
            chunking_strategy="by_title",
            extract_images=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
            strategy="hi_res",
        )

        for el in chunks:
            if isinstance(el, CompositeElement):
                nested_elements = getattr(el.metadata, "orig_elements", [])
                for sub_el in nested_elements:
                    if isinstance(sub_el, DocImage):
                        images.append(sub_el)
    except Exception as e:
        print(f"Error extracting images: {e}")
    return images

# Checks if an image is likely zoomed in based on its DPI and width
def is_likely_zoomed(img: PILImage.Image) -> bool:
    dpi = img.info.get("dpi", (72, 72))[0]

    # If DPI is not available or unreliable, fallback to dimensions
    if 100 <= dpi <= 600:
        width_inch = img.width / dpi
        if width_inch < 1.0:  # Smaller than 1 inch
            return True
        return False

    # Dpi is not reliable, check dimensions
    return img.width < 100 or img.height < 100  # Only consider images smaller than 100 pixels in width or height as zoomed in


# Converts a PIL Image to a numpy array and normalizes pixel values
# the pixel values to a range of 0-1
# If the image is grayscale, it adds a new axis to make it 3D.
def image_to_array(img: PILImage.Image) -> np.ndarray:
    arr = np.array(img).astype(np.float32) / 80.0
    if arr.ndim == 2:  # grayscale
        arr = arr[..., np.newaxis]
    return arr

# Checks if an image is likely a text image based on its contrast
# and dimensions. If the contrast is low or the width is less than 200 pixels,
# it is considered a text image.
def is_likely_text_image(img: PILImage.Image) -> bool:
    grayscale = img.convert("L")
    stat = ImageStat.Stat(grayscale)
    contrast = stat.stddev[0]
    return contrast < 15 or img.width < 200

# Checks if an image is a fragment based on its mean and standard deviation
# compared to a list of known fragment statistics. If the mean and stddev
# are close to any of the known fragment stats, it is considered a fragment.
def is_fragment(img_arr: np.ndarray, stats: List[Tuple[float, float]],
                threshold_mean=0.01, threshold_std=0.01) -> bool:
    mean, std = img_arr.mean(), img_arr.std()
    return any(
        abs(mean - m) < threshold_mean and abs(std - s) < threshold_std
        for m, s in stats
    )

# Filters out unwanted images using all filter functions
def filter_valid_images(doc_images: List[DocImage]) -> List[PILImage.Image]:
    seen_stats = []
    valid_images = []

    for doc_img in doc_images:
        try:
            if hasattr(doc_img, "image") and isinstance(doc_img.image, PILImage.Image):
                pil_img = doc_img.image
            elif hasattr(doc_img.metadata, "image_base64"):
                image_data = base64.b64decode(doc_img.metadata.image_base64)
                pil_img = PILImage.open(BytesIO(image_data)).convert("RGB")
            else:
                print("SKIPPED: could not extract image")
                continue
        except Exception as e:
            print(f"SKIPPED: error decoding image: {e}")
            continue

        if is_likely_text_image(pil_img):
            print("FILTERED: text-like image")
            continue
        if is_likely_zoomed(pil_img):
            print("FILTERED: zoomed image")
            continue

        img_arr = image_to_array(pil_img)
        if is_fragment(img_arr, seen_stats):
            print("FILTERED: fragment (duplicate-like)")
            continue

        seen_stats.append((img_arr.mean(), img_arr.std()))
        print("✅ ACCEPTED image")
        valid_images.append(pil_img)

    return valid_images



# Example usage:
# doc_images = extract_images_from_pdf("some.pdf") change to your PDF file path
# This will extract images from the PDF and return a list of DocImage objects.

# Then you can filter them using the filter_valid_images function.
# filtered_images = filter_valid_images(doc_images)