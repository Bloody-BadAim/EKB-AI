import unittest
from unittest.mock import patch, MagicMock
import sys

sys.modules["torch"] = MagicMock()  # Mock torch if not available
sys.modules["transformers"] = MagicMock()
sys.modules["PIL"] = MagicMock()
sys.modules["PIL.Image"] = MagicMock()

from src.interface import Console_uploader

class TestConsoleUploader(unittest.TestCase):
    def test_image_base64_to_embedding_invalid(self):
        # Should return None for invalid base64
        result = Console_uploader.image_base64_to_embedding("not_base64")
        self.assertIsNone(result)

    @patch("src.interface.Console_uploader.DocumentProcessor")
    def test_combine_extracted_data(self, mock_processor):
        mock_processor.return_value.combine_text_and_tables.return_value = "A\nB"
        result = Console_uploader.combine_extracted_data({}, ["table"], ["A", "B"])
        self.assertIn("A", result)

    @patch("src.interface.Console_uploader.DocumentProcessor")
    def test_translate_text_to_english(self, mock_processor):
        mock_processor.return_value.translate_nl_to_en.return_value = "This is a test."
        result = Console_uploader.translate_text_to_english({}, "Dit is een test.")
        self.assertIsInstance(result, str)

    @patch("src.interface.Console_uploader.DocumentProcessor")
    def test_create_chunks_from_text(self, mock_processor):
        mock_processor.return_value.create_chunks_from_text.return_value = []
        result = Console_uploader.create_chunks_from_text({}, [], "file.pdf")
        self.assertIsInstance(result, list)

if __name__ == "__main__":
    unittest.main()