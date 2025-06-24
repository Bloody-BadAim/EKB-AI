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

    def test_extract_page_and_file_metadata(self):
        dummy_doc = MagicMock()
        dummy_doc.metadata = {"page_number": 2, "file_name": "test.pdf"}
        dummy_doc.page_content = "Name of document: test.pdf\nPage numbers: 2"
        page, file_name = Console_retriever.extract_page_and_file(dummy_doc)
        self.assertEqual(page, 2)
        self.assertEqual(file_name, "test.pdf")

    def test_extract_page_and_file_fallback(self):
        dummy_doc = MagicMock()
        dummy_doc.metadata = {}
        dummy_doc.page_content = "Name of document: test.pdf\nPage numbers: 2"
        page, file_name = Console_retriever.extract_page_and_file(dummy_doc)
        self.assertEqual(page, "2")
        self.assertEqual(file_name, "test.pdf")

    def test_is_large_enough_image(self):
        from PIL import Image
        img = Image.new("RGB", (200, 200))
        self.assertTrue(Console_retriever.is_large_enough_image(img, min_size=150))
        img_small = Image.new("RGB", (100, 100))
        self.assertFalse(Console_retriever.is_large_enough_image(img_small, min_size=150))

    def test_is_image_large_enough_and_save(self):
        from PIL import Image
        import tempfile, os
        img = Image.new("RGB", (200, 200))
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = MagicMock()
            # Simuleer bytes van een PNG
            import io
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_data = img_bytes.getvalue()
            result = Console_retriever.is_image_large_enough_and_save(
                img_data, "testfile.pdf", 1, tmpdir, min_size=150
            )
            self.assertTrue(result)
            # Check of bestand is aangemaakt
            files = os.listdir(tmpdir)
            self.assertTrue(any(f.endswith(".png") for f in files))

    def test_clear_relevant_images_folder(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmpdir:
            testfile = os.path.join(tmpdir, "dummy.txt")
            with open(testfile, "w") as f:
                f.write("test")
            # Gebruik een submap als output_dir, zoals de functie verwacht
            output_dir = "relevante_images"
            output_path = os.path.join(tmpdir, output_dir)
            os.makedirs(output_path, exist_ok=True)
            with open(os.path.join(output_path, "old.png"), "w") as f:
                f.write("img")
            Console_retriever.clear_relevant_images_folder(tmpdir, output_dir=output_dir)
            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(os.listdir(output_path), [])

    def test_update_query_history(self):
        history = []
        result = Console_retriever.update_query_history(history, "vraag", ["antwoord"])
        self.assertEqual(result, [("vraag", ["antwoord"])])

    def test_load_settings_default(self):
        # Patch FileHandler.read_data om een dummy dict terug te geven
        with patch("src.interface.Console_retriever.FileHandler") as MockFileHandler:
            instance = MockFileHandler.return_value
            instance.read_data.return_value = {"test": 1}
            result = Console_retriever.load_settings()
            self.assertEqual(result, {"test": 1})

    def test_initialize_vectorstore_exception(self):
        # Patch VectorStoreManager om een exception te gooien
        with patch("src.interface.Console_retriever.VectorStoreManager") as MockVSM:
            MockVSM.side_effect = Exception("fail")
            with self.assertRaises(Exception):
                Console_retriever.initialize_vectorstore("dummy", {"embeddings name": "x", "retriever search type": "x", "retriever k value": 1, "retriever score threshold": 0.1})

    def test_translate_and_retrieve(self):
        # Patch DocumentProcessor.translate_nl_to_en en retriever.invoke
        with patch("src.interface.Console_retriever.DocumentProcessor") as MockDP:
            MockDP.translate_nl_to_en.return_value = "translated"
            retriever = MagicMock()
            retriever.invoke.return_value = ["doc1"]
            result = Console_retriever.translate_and_retrieve("vraag", retriever)
            self.assertEqual(result, ["doc1"])

if __name__ == "__main__":
    unittest.main()