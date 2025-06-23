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

# Converts a PIL Image to a base64 string
def image_to_array(img: PILImage.Image) -> np.ndarray:
    arr = np.array(img).astype(np.float32) / 80.0
    if arr.ndim == 2:  # grayscale
        arr = arr[..., np.newaxis]
    return arr

# Converts a PIL Image to a base64 string
def is_likely_text_image(img: PILImage.Image) -> bool:
    grayscale = img.convert("L")
    stat = ImageStat.Stat(grayscale)
    contrast = stat.stddev[0]
    return contrast < 15 or img.width < 200

# Extracts the mean and standard deviation of images in a PDF
def is_fragment(img_arr: np.ndarray, stats: List[Tuple[float, float]],
                threshold_mean=0.01, threshold_std=0.01) -> bool:
    mean, std = img_arr.mean(), img_arr.std()
    return any(
        abs(mean - m) < threshold_mean and abs(std - s) < threshold_std
        for m, s in stats
    )
