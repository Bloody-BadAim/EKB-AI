#!/usr/bin/env python3
"""Unit tests for PDF_Image_Extractor module."""

import sys
from pathlib import Path
import unittest
import base64
import numpy as np
from PIL import Image, ImageDraw
from unittest.mock import patch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.services.PDF_Image_Extractor import (
    extract_images_from_pdf,
    is_likely_text_image,
    is_fragment,
    image_to_array,
    is_likely_zoomed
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
        # no metadata at all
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

    def test_zoomed_due_to_low_dpi(self):
        img = Image.new("RGB", (300, 300), color="white")
        img.info["dpi"] = (72, 72)
        self.assertTrue(is_likely_zoomed(img))

    def test_zoomed_due_to_small_physical_width(self):
        img = Image.new("RGB", (80, 80), color="white")
        img.info["dpi"] = (150, 150)  # 80 px / 150 dpi = 0.53 inch
        self.assertTrue(is_likely_zoomed(img))

    def test_not_zoomed_high_dpi_large_image(self):
        img = Image.new("RGB", (600, 600), color="white")
        img.info["dpi"] = (300, 300)
        self.assertFalse(is_likely_zoomed(img))



if __name__ == "__main__":
    unittest.main(verbosity=2)
