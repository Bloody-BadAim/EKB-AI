
# DocumentProcessor Class Documentation

## Overview
The `DocumentProcessor` class is responsible for processing PDF documents, extracting text, tables, and images. It integrates `pdfplumber` for basic text extraction and `Unstructured` for advanced extraction, including tables and images. The class also offers text translation and chunking functionality.

## Initialization

```python
document_processor = DocumentProcessor(settings=None)
```

### Parameters:
- `settings` (Optional): A dictionary of custom settings. If not provided, the default settings will be used. Available settings:
  - `"invalid table threshold % filled"`: Percentage of table cells filled to be considered valid.
  - `"replace nr of patterns in text"`: Number of patterns to replace in the text.
  - `"chunk size"`: Size of the text chunks for splitting.
  - `"chunk overlap %"`: Overlap percentage between chunks.
  - `"nr of workers"`: Number of workers for concurrent processing.
  - `"include TOC"`: Whether to include the Table of Contents (TOC) in the extraction.
  - `"include tables"`: Whether to include tables in the extraction.
  - `"include images"`: Whether to include images in the extraction.

## Methods

### `translate_nl_to_en(text)`
Translates Dutch text to English using the Argos Translate library.

#### Parameters:
- `text` (str): The Dutch text to be translated.

#### Returns:
- (str): The translated English text.

### `process_pdf_text(pdf_file: UploadedFileMimic) -> Tuple[str, datetime.datetime, str, List[Table]]`
Processes a PDF file, extracting text, tables, and images.

#### Parameters:
- `pdf_file` (UploadedFileMimic): The PDF file to process.

#### Returns:
- `Tuple[str, datetime.datetime, str, List[Table]]`: A tuple containing the file name, last updated timestamp, combined text content, and extracted tables.

### `extract_chunks_with_unstructured(pdf_path: Union[str, BytesIO])`
Extracts chunks from a PDF using the `Unstructured` library.

#### Parameters:
- `pdf_path` (Union[str, BytesIO]): The path to the PDF file or a `BytesIO` stream.

#### Returns:
- `List`: A list of chunks extracted from the PDF.

### `extract_tables_with_unstructured(chunks) -> List[Table]`
Extracts tables from the chunks using the `Unstructured` library.

#### Parameters:
- `chunks` (List): The list of chunks to process.

#### Returns:
- `List[Table]`: A list of extracted tables.

### `extract_images_with_unstructured(chunks) -> List[str]`
Extracts images from the chunks using the `Unstructured` library.

#### Parameters:
- `chunks` (List): The list of chunks to process.

#### Returns:
- `List[str]`: A list of image metadata, including the page number and source.

### `format_unstructured_tables(tables: List[Table]) -> str`
Formats extracted tables from the `Unstructured` library into HTML format.

#### Parameters:
- `tables` (List[Table]): The list of extracted tables.

#### Returns:
- `str`: A string containing the formatted tables in HTML.

### `format_image(image: Image) -> str`
Formats the extracted image data into a string representation.

#### Parameters:
- `image` (Image): The image to format.
