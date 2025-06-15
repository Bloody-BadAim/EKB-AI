# RAG Pipeline with Table and Image Extraction

This project implements a Retrieval-Augmented Generation (RAG) pipeline for document processing, semantic search, and question answering. It supports advanced extraction of text, tables, and images from PDF documents, making them available for vector search and downstream LLM-based applications.

## Features
- **PDF Text Extraction**: Extracts and chunks text from PDF files for semantic search.
- **Table Extraction**: Optionally extracts tables from PDFs and includes them in the vector store.
- **Image Extraction**: Optionally extracts images and their metadata from PDFs.
- **Translation**: Supports Dutch-to-English translation for document content.
- **Vector Store Management**: Uses FAISS and HuggingFace embeddings for efficient document retrieval.
- **Console and Streamlit Interfaces**: Process documents via command line or web interface.

## Directory Structure
```
project-root/
├── src/
│   ├── core/
│   │   └── VectorStoreManager.py
│   ├── services/
│   │   └── DocumentProcessor.py
│   ├── interface/
│   │   └── Console_uploader.py
│   ├── data_access/
│   │   └── UploadedFileMimic.py
│   └── ...
├── Data/
│   └── <your-pdf-files>
├── requirements.txt
└── README.md
```

## Setup
1. **Clone the repository** and navigate to the project root.
2. **Create a virtual environment** (optional but recommended):
   ```sh
   python -m venv myenv
   source myenv/bin/activate  # On Windows: myenv\Scripts\activate
   ```
3. **Install dependencies**:
   ```sh
   pip install -r src/requirements.txt
   ```
4. **Add your PDF files** to the `Data/` directory.

## Usage
### Console Uploader
To process a PDF and create a vector store from the command line:
```sh
python -m src.interface.Console_uploader
```
- By default, it processes `Data/AttentionIsAllYouNeed.pdf`.
- Edit `src/interface/Console_uploader.py` to change the file or directory processed.

### Settings
- Settings are loaded from `src/settings.json` if present, otherwise defaults are used.
- To enable table and image extraction, ensure your settings include:
  ```json
  {
    "include tables": true,
    "include images": true
  }
  ```

## Main Components
- **DocumentProcessor**: Handles PDF parsing, text/table/image extraction, and chunking.
- **VectorStoreManager**: Manages vector store creation, updating, and saving.
- **Console_uploader**: Command-line interface for processing and uploading documents.

## Notes
- The pipeline uses [Unstructured](https://github.com/Unstructured-IO/unstructured) for advanced PDF parsing.
- Embeddings are generated using HuggingFace models and stored in FAISS for fast retrieval.
- Translation uses [Argos Translate](https://www.argosopentech.com/).

## Troubleshooting
- If you see `ModuleNotFoundError: No module named 'src'`, use the `-m` flag as shown above.
- For large PDFs, processing may take several minutes.
- Ensure your virtual environment is activated if you installed dependencies there.

### Common Warnings
- **"CropBox missing from /Page, defaulting to MediaBox"**: This is a normal warning that occurs when processing PDFs that don't have an explicit CropBox defined. The processor automatically uses the MediaBox (physical page size) instead. This doesn't affect the processing results and can be safely ignored.

## License
MIT License
