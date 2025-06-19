import unittest
from unittest.mock import MagicMock, patch
from src.core.VectorStoreManager import VectorStoreManager

class TestVectorStoreManager(unittest.TestCase):
    def setUp(self):
        # Mock settings
        self.settings = {
            "device": "cpu",
            "database_directory": "test_db",
            "batch_size": 2,
            "embeddings_model_path": "test-model",
            "extract_images": True,
            "include_tables": True,
            "cache_directory": "test_cache"
        }
        self.manager = VectorStoreManager(self.settings)

    @patch("src.core.VectorStoreManager.HuggingFaceEmbeddings")
    def test_get_embeddings_model(self, mock_embeddings):
        """Test that embeddings model is loaded and cached."""
        model_instance = MagicMock()
        mock_embeddings.return_value = model_instance
        model = self.manager.get_embeddings_model()
        print("Test: embeddings model loaded")
        self.assertIs(model, model_instance)
        # Second call should use cache
        model2 = self.manager.get_embeddings_model()
        self.assertIs(model, model2)

    def test_format_db_name(self):
        """Test database name formatting."""
        name = "Test DB!@# 2024"
        formatted = self.manager._format_db_name(name)
        print(f"Formatted DB name: {formatted}")
        self.assertEqual(formatted, "test_db_2024")

    def test_ensure_json_serializable(self):
        """Test that non-serializable objects become strings."""
        class Dummy:
            def __str__(self): return "dummy"
        obj = {"a": 1, "b": Dummy()}
        serializable = self.manager._ensure_json_serializable(obj)
        print(f"Serializable: {serializable}")
        self.assertEqual(serializable["b"], "dummy")

    def test_serialize_tables(self):
        """Test table serialization."""
        tables = [
            {"headers": ["A"], "rows": [["1"]], "format": "structured", "raw_text": "A\n1"},
            "plain text table"
        ]
        serialized = self.manager._serialize_tables(tables)
        print(f"Serialized tables: {serialized}")
        self.assertEqual(serialized[0]["headers"], ["A"])
        self.assertEqual(serialized[1]["format"], "text")

    def test_serialize_images(self):
        """Test image serialization with and without base64."""
        images = [
            {"base64": "abc123", "description": "desc", "page_number": 1},
            None
        ]
        serialized = self.manager._serialize_images(images)
        print(f"Serialized images: {serialized}")
        self.assertTrue(serialized[0]["has_base64"])
        self.assertFalse(serialized[1]["has_base64"])

    def test_reconstruct_images(self):
        """Test reconstructing images with base64 data."""
        self.manager._image_data_store = {"img_0": "abc123"}
        image_refs = [
            {"image_id": "img_0", "has_base64": True, "description": "desc"},
            {"image_id": "img_1", "has_base64": False, "description": "desc2"}
        ]
        reconstructed = self.manager._reconstruct_images(image_refs)
        print(f"Reconstructed images: {reconstructed}")
        self.assertIn("base64", reconstructed[0])
        self.assertNotIn("base64", reconstructed[1])

    def test_calculate_relevance(self):
        """Test relevance calculation logic."""
        text = "This is a test with a table and image"
        query = "test table"
        metadata = {"has_tables": True, "has_images": True, "section": "Test Section"}
        relevance = self.manager._calculate_relevance(text, query, metadata)
        print(f"Calculated relevance: {relevance}")
        self.assertTrue(0 < relevance <= 1.0)

    def test_save_and_load_metadata(self):
        """Test saving and loading metadata (mocked)."""
        import os
        import shutil
        db_path = "test_db/testcat/testdb"
        os.makedirs(db_path, exist_ok=True)
        pdf_files = []
        chunks = [{"metadata": {"detected_language": "en"}, "tables": [], "images": []}]
        start_time = 0
        self.manager._image_data_store = {"img_0": "abc123"}
        self.manager._save_metadata(db_path, pdf_files, chunks, start_time)
        # Check if metadata.json exists
        self.assertTrue(os.path.exists(os.path.join(db_path, "metadata.json")))
        # Clean up
        shutil.rmtree("test_db")

    def test_serialize_tables_error_handling(self):
        """Test fallback in _serialize_tables with invalid input."""
        result = self.manager._serialize_tables([object()])
        print(f"Result for invalid table input: {result}")
        # Controleer dat het resultaat een tekstuele representatie bevat
        self.assertEqual(result[0]["format"], "text")
        self.assertIn("object", result[0]["raw_text"])

    @patch("src.core.VectorStoreManager.HuggingFaceEmbeddings")
    def test_get_embeddings_model_error(self, mock_embeddings):
        """Test error handling when embeddings model fails to load."""
        mock_embeddings.side_effect = RuntimeError("Model loading failed")
        with self.assertRaises(RuntimeError) as context:
            self.manager.get_embeddings_model()
        print(f"Error message: {context.exception}")
        self.assertIn("Model loading failed", str(context.exception))

    def test_ensure_json_serializable_error(self):
        """Test error handling in _ensure_json_serializable with unserializable object."""
        class Unserializable:
            pass
        obj = {"a": Unserializable()}
        # _ensure_json_serializable zou het object moeten omzetten naar string zonder error
        result = self.manager._ensure_json_serializable(obj)
        print(f"Result for unserializable: {result}")
        self.assertIsInstance(result["a"], str)

    def test_format_db_name_empty(self):
        """Test error handling for empty database name."""
        formatted = self.manager._format_db_name("")
        print(f"Formatted empty DB name: '{formatted}'")
        self.assertEqual(formatted, "")

    def test_reconstruct_images_missing_data(self):
        """Test reconstructing images with missing image data."""
        self.manager._image_data_store = {}
        image_refs = [
            {"image_id": "img_missing", "has_base64": True, "description": "desc"}
        ]
        reconstructed = self.manager._reconstruct_images(image_refs)
        print(f"Reconstructed images with missing data: {reconstructed}")
        self.assertNotIn("base64", reconstructed[0])

    def test_vectorstoremanager_qa_smoketest(self):
        """
        QA smoketest: run main methods with minimal valid input to check for exceptions and logging.
        """
        try:
            # Test _format_db_name
            self.manager._format_db_name("Test DB 2025!")

            # Test _ensure_json_serializable
            self.manager._ensure_json_serializable({"a": 1, "b": [1, 2, 3]})

            # Test _serialize_tables with minimal input
            self.manager._serialize_tables([{"headers": ["A"], "rows": [["1"]], "format": "structured", "raw_text": "A\n1"}])

            # Test _serialize_images with minimal input
            self.manager._serialize_images([{"base64": "abc123", "description": "desc", "page_number": 1}])

            # Test _reconstruct_images with minimal input
            self.manager._image_data_store = {"img_0": "abc123"}
            self.manager._reconstruct_images([{"image_id": "img_0", "has_base64": True, "description": "desc"}])

            # Test _calculate_relevance
            self.manager._calculate_relevance("test text", "test", {"has_tables": False, "has_images": False, "section": ""})

            # Test get_statistics (should not raise)
            self.manager.get_statistics()

            print("QA smoketest: All main methods executed without uncaught exceptions.")
        except Exception as e:
            self.fail(f"QA smoketest failed with exception: {e}")

if __name__ == '__main__':
    unittest.main()