import unittest
from unittest.mock import patch, MagicMock
from io import BytesIO
from .DocumentProcessor import DocumentProcessor

# src/services/test_DocumentProcessor.py



class DummyElement:
    def __init__(self, text="", metadata=None, image=None):
        self.text = text
        self.metadata = metadata or MagicMock()
        self.image = image

class DummyNarrativeText(DummyElement):
    pass

class DummyListItem(DummyElement):
    pass

class DummyTitle(DummyElement):
    pass

class DummyHeader(DummyElement):
    pass

class DummyTable(DummyElement):
    pass

class DummyImage(DummyElement):
    pass

class DummyUploadedFileMimic:
    def __init__(self, name, content):
        self.name = name
        self._content = content
        self._pos = 0
    def read(self):
        return self._content
    def seek(self, pos):
        self._pos = pos

class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = DocumentProcessor(custom_settings={"chunk_size": 100, "chunk_overlap": 10})

    def test_clean_text(self):
        dirty = "This   is   a   test.\n\n\nWith   |   |   extra---dashes."
        cleaned = self.processor._clean_text(dirty)
        self.assertIn("This is a test.", cleaned)
        self.assertNotIn("   ", cleaned)
        self.assertNotIn("|", cleaned)
        self.assertIn("---", cleaned)

    def test_detect_language(self):
        dutch = "Dit is een test van de taalherkenning."
        english = "This is a test of language detection."
        unknown = ""
        self.assertIn(self.processor._detect_language(dutch), ["nl", "en"])
        self.assertIn(self.processor._detect_language(english), ["nl", "en"])
        self.assertEqual(self.processor._detect_language(unknown), "unknown")

    def test_extract_meaningful_words(self):
        text = "WF86X Washing Machine Installation Guide"
        words = self.processor._extract_meaningful_words(text)
        self.assertIsInstance(words, list)
        self.assertTrue(all(len(w) > 3 for w in words))

    def test_parse_text_table(self):
        table_text = "Header1 | Header2\nValue1 | Value2"
        result = self.processor._parse_text_table(table_text)
        self.assertEqual(result["headers"], ["Header1", "Header2"])
        self.assertEqual(result["rows"], [["Value1", "Value2"]])

        table_text2 = "A\tB\n1\t2"
        result2 = self.processor._parse_text_table(table_text2)
        self.assertEqual(result2["headers"], ["A", "B"])
        self.assertEqual(result2["rows"], [["1", "2"]])

    def test_combine_small_text_elements(self):
        elements = [
            DummyNarrativeText("short1"),
            DummyNarrativeText("short2"),
            DummyListItem("short3"),
            DummyNarrativeText("long enough text to not combine" * 10),
        ]
        combined = self.processor._combine_small_text_elements(elements)
        self.assertTrue(any("short1" in e.text and "short2" in e.text for e in combined if hasattr(e, "text")))
        self.assertTrue(any("long enough" in e.text for e in combined if hasattr(e, "text")))

    def test_improve_image_description_patterns(self):
        # Should match installation pattern
        element = DummyImage(text="Installatie schema")
        desc = self.processor._improve_image_description(element, surrounding_context="", section_context="")
        self.assertIn("Installation", desc)

        # Should fallback to meaningful words
        element2 = DummyImage(text="Random diagram text")
        desc2 = self.processor._improve_image_description(element2, surrounding_context="", section_context="")
        self.assertTrue(desc2.startswith("Diagram:") or desc2 == "Technical diagram or illustration")

    @patch("src.services.DocumentProcessor.partition_pdf")
    def test_process_pdf_success(self, mock_partition_pdf):
        # Mock partition_pdf to return a list of dummy elements
        mock_partition_pdf.return_value = [
            DummyTitle("Title"),
            DummyNarrativeText("Some text"),
            DummyTable("Header1 | Header2\nVal1 | Val2"),
            DummyImage(text="Installatie schema", metadata=MagicMock(image_base64="abc123")),
        ]
        # Minimal valid PDF header
        pdf_bytes = b"%PDF-1.4\n%Fake\n"
        file = DummyUploadedFileMimic("test.pdf", pdf_bytes + b"0" * 200)
        result = self.processor.process_pdf(file)
        self.assertIn("text", result)
        self.assertIn("tables", result)
        self.assertIn("images", result)
        self.assertIn("chunks", result)
        self.assertIn("metadata", result)
        self.assertGreaterEqual(len(result["chunks"]), 1)

    @patch("src.services.DocumentProcessor.partition_pdf")
    def test_process_pdf_invalid(self, mock_partition_pdf):
        # Not a PDF
        file = DummyUploadedFileMimic("bad.txt", b"not a pdf")
        result = self.processor.process_pdf(file)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tables"], [])
        self.assertEqual(result["images"], [])
        self.assertEqual(result["chunks"], [])

if __name__ == "__main__":
    unittest.main()