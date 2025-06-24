import unittest
from unittest.mock import patch, MagicMock
import sys

# Mock zware dependencies
with patch.dict('sys.modules', {
    'torch': MagicMock(),
    'transformers': MagicMock(),
    'PIL': MagicMock(),
    'PIL.Image': MagicMock(),
}):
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
        
    @patch("src.interface.Console_uploader.DocumentProcessor")
    @patch("src.interface.Console_uploader.image_base64_to_embedding")
    @patch("src.interface.Console_uploader.CLIPEmbeddingsWrapper")
    @patch("src.interface.Console_uploader.clip_model")
    @patch("src.interface.Console_uploader.clip_processor")
    def test_process_and_store_images_from_pdf(
        self, mock_clip_processor, mock_clip_model, mock_clip_wrapper, mock_img2emb, mock_processor
    ):
        # Mock extracted_images
        mock_img = MagicMock()
        mock_img.metadata = MagicMock()
        setattr(mock_img.metadata, "image_base64", "dGVzdA==")  # base64 for 'test'
        setattr(mock_img.metadata, "page_number", 1)
        setattr(mock_img.metadata, "file_name", "file.pdf")
        mock_processor.return_value.extract_images.return_value = [mock_img]
        mock_img2emb.return_value = [0.1, 0.2, 0.3]
        # Mock FAISS and Document
        with patch("langchain_community.vectorstores.FAISS") as mock_faiss, \
             patch("langchain.schema.Document"):
            mock_faiss.from_documents.return_value = MagicMock()
            mock_faiss.from_documents.return_value.save_local.return_value = None
            Console_uploader.process_and_store_images_from_pdf("file.pdf", {}, {1: "context"})

    @patch("src.interface.Console_uploader.FileHandler")
    @patch("src.interface.Console_uploader.DocumentProcessor")
    def test_process_all_pdfs_in_directory(self, mock_processor, mock_filehandler):
        # Mock FileHandler.read_data
        mock_filehandler.return_value.read_data.return_value = {}
        # Mock get_pdf_files_from_directory
        with patch("src.interface.Console_uploader.Path") as mock_path, \
             patch("src.interface.Console_uploader.extract_pdf_information") as mock_extract, \
             patch("src.interface.Console_uploader.combine_extracted_data") as mock_combine, \
             patch("src.interface.Console_uploader.translate_text_to_english") as mock_translate, \
             patch("src.interface.Console_uploader.create_chunks_from_text") as mock_chunks, \
             patch("src.interface.Console_uploader.process_and_store_images_from_pdf") as mock_proc_img:
            mock_path.return_value.__truediv__.return_value = mock_path.return_value
            mock_path.return_value.resolve.return_value = mock_path.return_value
            mock_path.return_value.parent.parent.parent = mock_path.return_value
            mock_path.return_value.__str__.return_value = "dummy"
            mock_extract.return_value = (["table"], ["text"])
            mock_combine.return_value = "combined"
            mock_translate.return_value = "translated"
            mock_chunks.return_value = [MagicMock(metadata={"page_number": 1}, page_content="text")]
            mock_proc_img.return_value = None
            # Simuleer os.walk
            with patch("os.walk") as mock_walk:
                mock_walk.return_value = [("root", [], ["file.pdf"])]
                Console_uploader.process_all_pdfs_in_directory()

if __name__ == "__main__":
    unittest.main()