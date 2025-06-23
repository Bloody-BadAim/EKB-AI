#!/usr/bin/env python3
"""Unit tests for PDF_Image_Extractor module."""

import sys
from pathlib import Path
import unittest
import base64
import numpy as np
from PIL import Image, ImageDraw
from unittest.mock import patch
from io import BytesIO
from unstructured.documents.elements import Image as DocImage
from types import SimpleNamespace

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.services.PDF_Image_Extractor import (
    extract_images_from_pdf,
    is_likely_text_image,
    is_fragment,
    image_to_array,
    is_likely_zoomed,
    filter_valid_images
)


class TestPDFImageExtractor(unittest.TestCase):
    """Tests for the extract_images_from_pdf function."""

    @patch('src.services.PDF_Image_Extractor.partition_pdf')
    def test_extract_single_image(self, mock_partition):
        from unstructured.documents.elements import CompositeElement, Image as DocImage
        from types import SimpleNamespace

        dummy_image = DocImage("dummy")
        dummy_image.metadata = SimpleNamespace(image_base64=base64.b64encode(b"image1").decode())

        composite = CompositeElement("block")
        composite.metadata.orig_elements = [dummy_image]
        mock_partition.return_value = [composite]

        images = extract_images_from_pdf("mock.pdf")
        self.assertEqual(len(images), 1)

    @patch('src.services.PDF_Image_Extractor.partition_pdf')
    def test_extract_multiple_images(self, mock_partition):
        from unstructured.documents.elements import CompositeElement, Image as DocImage
        from types import SimpleNamespace

        dummy_images = []
        for i in range(3):
            img = DocImage(f"img{i}")
            img.metadata = SimpleNamespace(image_base64=base64.b64encode(f"img{i}".encode()).decode())
            dummy_images.append(img)

        composite = CompositeElement("block")
        composite.metadata.orig_elements = dummy_images
        mock_partition.return_value = [composite]

        images = extract_images_from_pdf("mock.pdf")
        self.assertEqual(len(images), 3)

    @patch('src.services.PDF_Image_Extractor.partition_pdf')
    def test_extract_images_empty_partition(self, mock_partition):
        mock_partition.return_value = []
        images = extract_images_from_pdf("mock.pdf")
        self.assertEqual(images, [])

    @patch('src.services.PDF_Image_Extractor.partition_pdf')
    def test_extract_image_missing_metadata(self, mock_partition):
        from unstructured.documents.elements import CompositeElement, Image as DocImage

        img = DocImage("no_metadata")
        composite = CompositeElement("block")
        composite.metadata.orig_elements = [img]
        mock_partition.return_value = [composite]

        try:
            images = extract_images_from_pdf("mock.pdf")
            self.assertEqual(len(images), 1)
        except Exception as e:
            self.fail(f"Should not raise even if metadata is missing: {e}")


class TestPDFImageFilterLogic(unittest.TestCase):
    """Tests for image filtering logic."""

    def test_text_like_low_contrast(self):
        img = Image.new("L", (100, 100), color=130)
        self.assertTrue(is_likely_text_image(img))

    def test_text_like_small_image(self):
        img = Image.new("RGB", (150, 150), color="white")
        self.assertTrue(is_likely_text_image(img))

    def test_not_text_like_high_contrast_pattern(self):
        img = Image.new("L", (300, 300), color=0)
        draw = ImageDraw.Draw(img)
        for i in range(0, 300, 10):
            draw.line((i, 0, i, 300), fill=255)
        self.assertFalse(is_likely_text_image(img))

    def test_is_fragment_with_similar_stats(self):
        img = Image.new("L", (100, 100), color=120)
        arr = image_to_array(img)
        stats = [(arr.mean() + 0.005, arr.std() + 0.005)]  # Within threshold
        self.assertTrue(is_fragment(arr, stats))

    def test_is_fragment_with_dissimilar_stats(self):
        img = Image.new("L", (100, 100), color=120)
        arr = image_to_array(img)
        stats = [(arr.mean() + 0.1, arr.std() + 0.1)]  # Outside threshold
        self.assertFalse(is_fragment(arr, stats))

    def test_image_to_array_rgb_and_grayscale(self):
        img_rgb = Image.new("RGB", (20, 20), color="green")
        arr_rgb = image_to_array(img_rgb)
        self.assertEqual(arr_rgb.shape, (20, 20, 3))

        img_gray = Image.new("L", (20, 20), color=50)
        arr_gray = image_to_array(img_gray)
        self.assertEqual(arr_gray.shape, (20, 20, 1))

    def test_zoomed_due_to_small_dimensions(self):
        img = Image.new("RGB", (80, 80), color="white")
        self.assertTrue(is_likely_zoomed(img))

    def test_filter_keeps_valid_image(self):
        valid_img = Image.new("RGB", (300, 300), color="green")
        draw = ImageDraw.Draw(valid_img)
        draw.rectangle((50, 50, 250, 250), fill="black")  # Add contrast

        valid_base64 = base64.b64encode(self.image_to_bytes(valid_img)).decode()
        doc = DocImage("valid")
        doc.metadata = SimpleNamespace(image_base64=valid_base64)

        filtered = filter_valid_images([doc])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].size, (300, 300))

    def test_filter_removes_zoomed_image(self):
        zoomed_img = Image.new("RGB", (80, 80), color="white")
        zoomed_base64 = base64.b64encode(self.image_to_bytes(zoomed_img)).decode()
        doc = DocImage("zoomed")
        doc.metadata = SimpleNamespace(image_base64=zoomed_base64)

        filtered = filter_valid_images([doc])
        self.assertEqual(len(filtered), 0)

    def test_filter_removes_textlike_image(self):
        text_img = Image.new("L", (300, 300), color=128)
        text_base64 = base64.b64encode(self.image_to_bytes(text_img)).decode()
        doc = DocImage("textlike")
        doc.metadata = SimpleNamespace(image_base64=text_base64)

        filtered = filter_valid_images([doc])
        self.assertEqual(len(filtered), 0)

    def test_filter_removes_fragment_image(self):
        # Make two images that are very similar
        img1 = Image.new("RGB", (300, 300), color="green")
        draw1 = ImageDraw.Draw(img1)
        draw1.rectangle((50, 50, 250, 250), fill="black")

        # Make a copy to simulate a fragment
        img2 = img1.copy()

        base64_img1 = base64.b64encode(self.image_to_bytes(img1)).decode()
        base64_img2 = base64.b64encode(self.image_to_bytes(img2)).decode()

        doc1 = DocImage("original")
        doc1.metadata = SimpleNamespace(image_base64=base64_img1)
        doc2 = DocImage("fragment")
        doc2.metadata = SimpleNamespace(image_base64=base64_img2)

        filtered = filter_valid_images([doc1, doc2])
        self.assertEqual(len(filtered), 1)


    def image_to_bytes(self, img):
        """Helper to convert PIL Image to bytes with fixed DPI."""
        buffer = BytesIO()
        img.save(buffer, format="PNG", dpi=(300, 300))
        return buffer.getvalue()


if __name__ == "__main__":
    unittest.main(verbosity=2)
