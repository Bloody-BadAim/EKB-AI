import unittest
import os
from src.services.DocumentProcessor import DocumentProcessor
from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.UploadedFileMimic import UploadedFileMimic

class TestFAISSDatabase(unittest.TestCase):
    def setUp(self):
        # Simulate an uploaded PDF file
        self.pdf_path = "../../data/AttentionIsAllYouNeed.pdf"
        with open(self.pdf_path, "rb") as f:
            self.pdf_file = UploadedFileMimic(name="AttentionIsAllYouNeed.pdf", content=f.read())

        # Initialize DocumentProcessor and VectorStoreManager
        self.processor = DocumentProcessor()
        self.vectorstore_manager = VectorStoreManager({"database directory path": "test_faiss_db"})

    def test_faiss_database_integration(self):
        # Create FAISS database from PDF
        self.vectorstore_manager.create_vectorstore_from_pdf(
            pdf_files=[self.pdf_file],
            document_processor=self.processor
        )

        # Verify the vector store was created
        db_path = os.path.join("test_faiss_db", "pdf--faiss-databases")
        self.assertTrue(os.path.exists(db_path), "Vector store was not created")

if __name__ == "__main__":
    unittest.main()