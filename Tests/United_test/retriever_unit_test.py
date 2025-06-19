import unittest
from unittest.mock import MagicMock, patch

from src.interface import Console_retriever

class TestConsoleRetriever(unittest.TestCase):
    def test_parse_page_numbers_int(self):
        self.assertEqual(Console_retriever.parse_page_numbers(5), [5])

    def test_parse_page_numbers_str(self):
        self.assertEqual(Console_retriever.parse_page_numbers("7"), [7])
        self.assertEqual(Console_retriever.parse_page_numbers("3-5"), [3, 4, 5])
        self.assertEqual(Console_retriever.parse_page_numbers("3 - 5"), [3, 4, 5])

    def test_parse_page_numbers_list(self):
        self.assertEqual(Console_retriever.parse_page_numbers([1, "2-3"]), [1, 2, 3])

    def test_serialize_query_history(self):
        dummy_doc = MagicMock()
        dummy_doc.page_content = "abc"
        dummy_doc.metadata = {"page_number": 1}
        history = [("vraag", [dummy_doc])]
        result = Console_retriever.serialize_query_history(history)
        self.assertIsInstance(result, list)
        self.assertEqual(result[0]["query"], "vraag")

    def test_extract_page_and_file(self):
        dummy_doc = MagicMock()
        dummy_doc.metadata = {"page_number": 2, "file_name": "test.pdf"}
        dummy_doc.page_content = "Name of document: test.pdf\nPage numbers: 2"
        page, file_name = Console_retriever.extract_page_and_file(dummy_doc)
        self.assertEqual(page, 2)
        self.assertEqual(file_name, "test.pdf")

if __name__ == "__main__":
    unittest.main()