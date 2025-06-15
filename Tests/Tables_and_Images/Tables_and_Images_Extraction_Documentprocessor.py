import unittest
import io
from src.services.DocumentProcessor import DocumentProcessor


class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        # Simulate an uploaded PDF file
        self.pdf_path = "../../data/AttentionIsAllYouNeed.pdf"
        with open(self.pdf_path, "rb") as f:
            self.pdf_file = io.BytesIO(f.read())

        # Initialize DocumentProcessor
        self.processor = DocumentProcessor()

    def test_extract_chunks(self):
        # Test chunk extraction
        chunks = self.processor._extract_chunks_with_unstructured(self.pdf_file)
        self.assertIsInstance(chunks, list, "Chunks should be a list")
        self.assertGreater(len(chunks), 0, "Chunks should not be empty")

    def test_separate_chunks(self):
        # Test separating chunks into text, tables, and images
        chunks = self.processor._extract_chunks_with_unstructured(self.pdf_file)
        texts, tables, images = self.processor._separate_chunks(chunks)

        self.assertIsInstance(texts, list, "Texts should be a list")
        self.assertIsInstance(tables, list, "Tables should be a list")
        self.assertIsInstance(images, list, "Images should be a list")

        # Optionally, check for specific expected results
        print(f"Found {len(images)} images")
        print(f"Found {len(tables)} tables")
        print(tables)
        print(images)


if __name__ == "__main__":
    unittest.main()