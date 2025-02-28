# Project AAI EKB

# Document Processing & Vector Store System

## Overview
This system processes PDF documents, extracts text and tabular data, and creates searchable vector stores using FAISS (Facebook AI Similarity Search) and HuggingFace embeddings. It's designed to enable semantic search capabilities across document collections.

## Components

### Key Classes

1. **VectorStoreManager**
   - Manages the creation, loading, and deletion of vector stores
   - Handles document processing workflows
   - Supports incremental updates to existing vector stores

2. **DocumentProcessor**
   - Extracts text and tables from PDFs
   - Processes tables and validates their content
   - Translates content between Dutch and English
   - Creates optimized text chunks for embedding

3. **FileHandler**
   - Handles file organization and processing
   - Validates uploaded documents

4. **Console Applications**
   - `Console_uploader.py`: Command-line tool for uploading documents to vector stores
   - `Console_retriever.py`: Command-line tool for querying vector stores

## Key Features

- **Multi-language Support**: Automated translation between Dutch and English using Argostranslate
- **Parallel Processing**: Utilizes both process and thread pools for efficient document processing
- **Table Handling**: Intelligent extraction and validation of tabular data
- **Incremental Updates**: Ability to add documents to existing vector stores
- **Optimized Chunking**: Text splitting with overlap for better semantic search results
- **Memory Management**: Explicit GPU memory cleanup to prevent CUDA OOM errors

## How It Works

1. **Document Upload**:
   - Files are collected from a specified directory
   - Each document is processed to extract text and tables
   - Text is optionally translated from Dutch to English

2. **Vector Store Creation**:
   - Text is split into chunks with controlled overlap
   - Chunks are embedded using HuggingFace models
   - FAISS indexes are created for vector similarity search
   - Metadata is preserved for source tracking

3. **Querying**:
   - User queries are processed and optionally translated
   - Vector similarity search retrieves relevant document chunks
   - Results maintain reference to source documents and page numbers

## Configuration

The system uses a settings.json file with the following key parameters:

```json
{
  "embeddings model files": "path/to/models",
  "database directory path": "path/to/databases",
  "embeddings name": "sentence-transformers/all-MiniLM-L6-v2",
  "nr of workers": 1,
  "invalid table threshold % filled": 25,
  "replace nr of patterns in text": 4,
  "chunk size": 1024,
  "chunk overlap %": 20,
  "include TOC": false,
  "include tables": false,
  "retriever search type": "similarity",
  "retriever k value": 4,
  "retriever score threshold": 0.5
}
```

## Usage

### Creating a Vector Store

```python
from VectorStoreManager import VectorStoreManager
from FileHandler import FileHandler

file_handler = FileHandler()
settings = file_handler.read_data("settings.json")
vector_store_manager = VectorStoreManager(settings)

files = file_handler.get_documents_from_directory("path/to/files")
vector_store_manager.create_new_saved_vectorstore(
    save_as="my_vector_store",
    files=files,
    department="Marketing"
)
```

### Querying a Vector Store

```python
from VectorStoreManager import VectorStoreManager
from FileHandler import FileHandler

file_handler = FileHandler()
settings = file_handler.read_data("settings.json")
vector_store_manager = VectorStoreManager(settings)

# Load existing vector store
folder_path = "path/to/vector_store"
vectorstore = vector_store_manager.load_vector_db(
    folder_path=folder_path,
    embeddings_model=settings["embeddings name"]
)

# Create retriever
retriever = vectorstore.as_retriever(
    search_type=settings["retriever search type"],
    search_kwargs={
        "k": settings["retriever k value"],
        "score_threshold": settings["retriever score threshold"]
    }
)

# Query
query = "What is the project timeline?"
results = retriever.invoke(query)
```

## Dependencies

- langchain
- FAISS
- HuggingFace Transformers
- pdfplumber
- argostranslate
- pandas
- tqdm
- PyTorch

## Virtual Environment

Both console applications are designed to run in a virtual environment named "myenv". If executed outside this environment, they will automatically switch to using the correct Python interpreter.
