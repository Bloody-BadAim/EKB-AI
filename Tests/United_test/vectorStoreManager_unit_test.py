import unittest
import datetime
from unittest.mock import patch, MagicMock

from src.core.VectorStoreManager import VectorStoreManager

class TestVectorStoreManager(unittest.TestCase):
    def setUp(self):
        self.manager = VectorStoreManager(settings={"nr of workers": 1})

    def test_add_date_to_string(self):
        result = self.manager.add_date_to_string("testname")
        self.assertIn("testname", result)
        self.assertIn("-", result)  # Date should be present

    def test_add_embeddingsname_to_string(self):
        result = self.manager.add_embeddingsname_to_string("testname", "sentence-transformers/all-MiniLM-L6-v2")
        self.assertIn("testname", result)
        self.assertIn("SLASH", result)

    def test_prepare_save_as_name(self):
        result = self.manager.prepare_save_as_name("testname")
        self.assertIn("testname", result)

    def test_check_existing_folder_not_found(self):
        # Should return None for non-existing folder
        result = self.manager.check_existing_folder("nonexistent_department", "noname", "noembeddings")
        self.assertIsNone(result)

    def test_get_unique_document_names_from_indexfile_not_found(self):
        # Should return empty set for non-existing file
        result = self.manager.get_unique_document_names_from_indexfile("nonexistent_index.pkl")
        self.assertIsInstance(result, set)
        self.assertEqual(len(result), 0)

    def test_process_and_embed_tables_empty(self):
        # Should return None if no tables
        result = self.manager.process_and_embed_tables([], None)
        self.assertIsNone(result)

    def test_process_and_embed_images_empty(self):
        # Should return None if no images
        result = self.manager.process_and_embed_images([], None)
        self.assertIsNone(result)

    def test_create_vectorstore_from_chunks_empty(self):
        # Should return a FAISS object or None if empty
        result = self.manager.create_vectorstore_from_chunks([], None)
        self.assertIsNone(result)

    def test_handle_results_no_vectorstore(self):
        # Should not raise if vectorstore is None
        try:
            self.manager.handle_results(None, None, [], 1, 1, "dep", "saveas")
        except Exception as e:
            self.fail(f"handle_results raised an exception: {e}")

    @patch("src.core.VectorStoreManager.HuggingFaceEmbeddings")
    def test_load_vector_db_not_found(self, mock_embeddings):
        mock_embeddings.return_value = MagicMock()
        with self.assertRaises(ValueError):
            self.manager.load_vector_db("nonexistent_folder")

if __name__ == "__main__":
    unittest.main()