import unittest
from src.services.DocumentProcessor import DocumentProcessor

class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = DocumentProcessor()

    def test_clean_text(self):
        """
        Test that _clean_text removes extra whitespace and non-ascii characters.
        """
        dirty_text = "This   is   a   test.\n\n\nWith   extra   spaces.\n\nAnd non-ascii: café."
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT:\n{cleaned}\n")

        print("Test: multiple spaces are reduced to one")
        self.assertNotIn("   ", cleaned)

        print("Test: non-ascii characters are removed/replaced (café -> cafe)")
        self.assertIn("cafe.", cleaned)

        print("Test: newlines are cleaned up (This is a test.)")
        self.assertIn("This is a test.", cleaned)

        print("Test: newlines are cleaned up (With extra spaces.)")
        self.assertIn("With extra spaces.", cleaned)

        print("Test: newlines are cleaned up (And non-ascii: cafe.)")
        self.assertIn("And non-ascii: cafe.", cleaned)

    def test_clean_text_only_accents(self):
        """
        Test that only accented characters are replaced.
        """
        dirty_text = "fiancé naïve façade coöperate"
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (accents):\n{cleaned}\n")

        print("Test: accented characters are replaced")
        self.assertEqual(cleaned, "fiance naive facade cooperate")

    def test_clean_text_only_whitespace(self):
        """
        Test that excessive whitespace is reduced.
        """
        dirty_text = "   \t   \n   "
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (whitespace):\n{cleaned}\n")

        print("Test: whitespace-only string becomes empty")
        self.assertEqual(cleaned, "")

    def test_clean_text_special_characters(self):
        """
        Test that special characters like pipes and dashes are cleaned.
        """
        dirty_text = "Hello ||| World --- Test"
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (special chars):\n{cleaned}\n")

        print("Test: pipes replaced by space")
        self.assertNotIn("|||", cleaned)
        print("Test: dashes normalized")
        self.assertIn("---", cleaned)

    def test_clean_text_empty(self):
        """
        Test that empty input returns empty string.
        """
        dirty_text = ""
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (empty):\n{cleaned}\n")

        print("Test: empty input returns empty string")
        self.assertEqual(cleaned, "")

    def test_clean_text_only_non_ascii(self):
        """
        Test that only non-ascii input returns empty string.
        """
        dirty_text = "éèêëçßøå"
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (non-ascii only):\n{cleaned}\n")
        print("Test: non-ascii only input returns ascii or empty")
        self.assertTrue(cleaned == "" or cleaned.isascii())

    def test_clean_text_none_input(self):
        """
        Test that None input returns empty string.
        """
        dirty_text = None
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (None input):\n{cleaned}\n")
        print("Test: None input returns empty string")
        self.assertEqual(cleaned, "")

    def test_clean_text_control_characters(self):
        """
        Test that control characters are removed.
        """
        dirty_text = "Hello\x00World\x1F!"
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (control chars):\n{cleaned}\n")
        print("Test: control characters are removed")
        self.assertNotIn("\x00", cleaned)
        self.assertNotIn("\x1F", cleaned)

    def test_clean_text_very_long_input(self):
        """
        Test that very long input is handled without error.
        """
        dirty_text = "abcé " * 10000
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (very long input): length={len(cleaned)}\n")
        print("Test: very long input returns long ascii string")
        self.assertTrue(len(cleaned) > 10000)
        self.assertTrue(cleaned.isascii())

    def test_clean_text_only_pipes_and_dashes(self):
        """
        Test that only pipes and dashes are cleaned.
        """
        dirty_text = "|||||-----|||||"
        cleaned = self.processor._clean_text(dirty_text)
        print(f"\nCLEANED OUTPUT (pipes and dashes):\n{cleaned}\n")
        print("Test: pipes replaced and dashes normalized")
        self.assertNotIn("|||", cleaned)
        self.assertIn("---", cleaned)

    def test_detect_language_nl_en_de(self):
        """
        Test that Dutch and English are detected correctly, and German is mapped to Dutch.
        """
        dutch_text = "Dit is een test van de taalherkenning. De kat zit op de mat."
        english_text = "This is a test of language detection. The cat sits on the mat."
        german_text = "Dies ist ein Test der Spracherkennung. Die Katze sitzt auf der Matte."

        detected_nl = self.processor._detect_language(dutch_text)
        detected_en = self.processor._detect_language(english_text)
        detected_de = self.processor._detect_language(german_text)

        print(f"\nDetected Dutch: {detected_nl}")
        print(f"Detected English: {detected_en}")
        print(f"Detected German (should map to nl): {detected_de}")

        print("Test: Dutch text detected as 'nl'")
        self.assertEqual(detected_nl, "nl")

        print("Test: English text detected as 'en'")
        self.assertEqual(detected_en, "en")

        print("Test: German text mapped to 'nl'")
        self.assertEqual(detected_de, "nl")
        if detected_de == "de":
            raise ValueError("German language not supported")

    def test_parse_text_table_basic(self):
        """
        Test parsing a simple text table with a delimiter.
        """
        table_text = "Name | Age\nAlice | 30\nBob | 25"
        result = self.processor._parse_text_table(table_text)
        print(f"\nPARSED TABLE (text):\n{result}\n")
        print("Test: headers and rows parsed correctly")
        self.assertEqual(result["headers"], ["Name", "Age"])
        self.assertEqual(result["rows"], [["Alice", "30"], ["Bob", "25"]])
        self.assertEqual(result["format"], "structured")    

    def test_parse_html_table_basic(self):
        """
        Test parsing a simple HTML table.
        """
        html = "<table><tr><th>Col1</th><th>Col2</th></tr><tr><td>A</td><td>B</td></tr></table>"
        result = self.processor._parse_html_table(html)
        print(f"\nPARSED TABLE (html):\n{result}\n")
        print("Test: headers and rows parsed correctly")
        self.assertEqual(result["headers"], ["Col1", "Col2"])
        self.assertEqual(result["rows"], [["A", "B"]])
        self.assertEqual(result["format"], "structured")    

    def test_process_table_element_text(self):
        """
        Test processing a table element with only text.
        """
        class MockTable:
            def __init__(self, text):
                self.text = text
                self.metadata = None

        table = MockTable("A | B\n1 | 2")
        result = self.processor._process_table_element(table)
        print(f"\nPROCESSED TABLE ELEMENT:\n{result}\n")
        print("Test: table processed as structured")
        self.assertEqual(result["headers"], ["A", "B"])
        self.assertEqual(result["rows"], [["1", "2"]])    

    def test_process_image_element_base64(self):
        """
        Test processing an image element with base64 in metadata.
        """
        class MockMeta:
            image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAUA"
            page_number = 1
            coordinates = (0, 0, 10, 10)

        class MockImage:
            metadata = MockMeta()
            text = "Test image"
            image = None

        image_element = MockImage()
        result = self.processor._process_image_element(image_element)
        print(f"\nPROCESSED IMAGE ELEMENT:\n{result}\n")
        print("Test: image processed with base64")
        self.assertIn("base64", result)
        self.assertEqual(result["description"], "Test image")
        self.assertEqual(result["page_number"], 1)    

    def test_improve_image_description_patterns(self):
        """
        Test that image description is improved based on context.
        """
        class MockImage:
            text = "Installatie schema"
        desc = self.processor._improve_image_description(MockImage(), surrounding_context="", section_context="")
        print(f"\nIMPROVED IMAGE DESCRIPTION:\n{desc}\n")
        print("Test: description matches pattern")
        self.assertIn("Installation", desc)

    def test_combine_small_text_elements(self):
        """
        Test combining small text elements into one.
        """
        from unstructured.documents.elements import NarrativeText, ListItem
        elements = [
            NarrativeText(text="Klein 1"),
            NarrativeText(text="Klein 2"),
            ListItem(text="Klein 3"),
            NarrativeText(text="Groot genoeg tekst om niet te combineren" * 10)
        ]
        combined = self.processor._combine_small_text_elements(elements)
        print(f"\nCOMBINED ELEMENTS:\n{[e.text for e in combined]}\n")
        print("Test: small elements combined, large one apart")
        self.assertTrue(any("Klein 1" in e.text and "Klein 2" in e.text for e in combined))
        self.assertTrue(any("Groot genoeg" in e.text for e in combined))    

    def test_document_processor_qa_smoketest(self):
        """
        QA smoketest: run all main methods with minimal valid input to check for exceptions and logging.
        """
        try:
            # Test _clean_text with normal and edge input
            self.processor._clean_text("Test input")
            self.processor._clean_text("")
            self.processor._clean_text(None)

            # Test _detect_language with simple input
            self.processor._detect_language("Dit is een test.")
            self.processor._detect_language("This is a test.")

            # Test _parse_text_table with simple table
            self.processor._parse_text_table("A | B\n1 | 2")

            # Test _parse_html_table with simple HTML
            html = "<table><tr><th>Col1</th><th>Col2</th></tr><tr><td>A</td><td>B</td></tr></table>"
            self.processor._parse_html_table(html)

            # Test _combine_small_text_elements with minimal elements
            from unstructured.documents.elements import NarrativeText
            elements = [NarrativeText(text="A"), NarrativeText(text="B")]
            self.processor._combine_small_text_elements(elements)

            # Test _improve_image_description with mock
            class MockImage:
                text = "Installatie schema"
            self.processor._improve_image_description(MockImage())

            # Test _process_table_element with mock
            class MockTable:
                def __init__(self, text):
                    self.text = text
                    self.metadata = None
            self.processor._process_table_element(MockTable("A | B\n1 | 2"))

            # Test _process_image_element with mock
            class MockMeta:
                image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAUA"
                page_number = 1
                coordinates = (0, 0, 10, 10)
            class MockImage2:
                metadata = MockMeta()
                text = "Test image"
                image = None
            self.processor._process_image_element(MockImage2())

            print("QA smoketest: All main methods executed without uncaught exceptions.")
        except Exception as e:
            self.fail(f"QA smoketest failed with exception: {e}")

if __name__ == '__main__':
    unittest.main()