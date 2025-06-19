import unittest
from io import BytesIO
import datetime

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic

class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = DocumentProcessor(settings={"include tables": False, "include images": False})

    def test_translate_nl_to_en(self):
        result = self.processor.translate_nl_to_en("Dit is een test.")
        self.assertIsInstance(result, str)

    def test_remove_patterns(self):
        text = "Dit is een test (cid:1234) met veel    spaties."
        cleaned = self.processor.remove_patterns(text)
        self.assertNotIn("(cid:", cleaned)

    def test_extract_text_with_pdfplumber_empty(self):
        # Test with empty BytesIO (should not raise)
        empty_pdf = BytesIO()
        result = self.processor.extract_text_with_pdfplumber(empty_pdf)
        self.assertIsInstance(result, list)

    def test_create_chunks_from_text(self):
        texts = [(1, "Pagina 1 tekst"), (2, "Pagina 2 tekst")]
        chunks = self.processor.create_chunks_from_text(texts, "test.pdf", datetime.datetime.now())
        self.assertTrue(all(hasattr(chunk, "page_content") for chunk in chunks))

    def test_combine_text_and_tables(self):
        combined = self.processor.combine_text_and_tables([], ["A", "B"], include_tables=False)
        self.assertIn("A", combined)
        self.assertIn("B", combined)

    def test_process_pdf_text_empty(self):
        # Should not raise, even if PDF is empty
        empty_pdf = BytesIO()
        file_name, last_updated, texts, tables = self.processor.process_pdf_text(empty_pdf, "empty.pdf")
        self.assertIsInstance(texts, list)
        self.assertIsInstance(tables, list)

    def test_process_pdf_empty(self):
        # Should not raise, even if PDF is empty
        empty_pdf = UploadedFileMimic("empty.pdf", b"")
        chunks, tables = self.processor.process_pdf(empty_pdf, "empty.pdf")
        self.assertIsInstance(chunks, list)
        self.assertIsInstance(tables, list)

    def test_process_multiple_pdfs_empty(self):
        chunks, tables = self.processor.process_multiple_pdfs([])
        self.assertIsInstance(chunks, list)
        self.assertIsInstance(tables, list)

    def test_extract_images_empty(self):
        # Should not raise, even if PDF is empty
        empty_pdf = BytesIO()
        images = self.processor.extract_images(empty_pdf, "empty.pdf")
        self.assertIsInstance(images, list)

if __name__ == "__main__":
    unittest.main()