# 📚 Multimodal RAG System – Code Documentation

This document provides structured documentation for the major Python modules in the Multimodal RAG system.

---

## 🧩 Modules Overview

| Module | Description |
|--------|-------------|
| `DocumentProcessor.py` | Processes PDFs into structured chunks including text, tables, and images. |
| `UploadedFileMimic.py` | Simulates uploaded file objects for consistent handling. |
| `streamlit_rag_interface.py` | Streamlit app interface for PDF upload, processing, querying, and displaying results. |
| `VectorStoreManager.py` | Manages vectorstore creation, embedding, and multimodal content serialization. |
| `Model.py` | Manages LLM initialization and conversation chaining with LangChain and LlamaCpp. |
| `enhanced_console_scripts.py` | CLI interface to upload and retrieve vectorstore data with advanced stats. |
| `ConfigManager.py` | Loads and saves app settings and user metadata using FileHandler. |
| `FileHandler.py` | Manages file-level operations, security checks, and file filtering. |

---

## 📄 `DocumentProcessor.py`

- **Class:** `DocumentProcessor`
- **Purpose:** Extracts and processes PDFs into multimodal chunks.
- **Key Features:**
  - High/low-res PDF processing using `unstructured.partition.pdf`.
  - Extracts `Text`, `Table`, `Image`, and infers structure.
  - Splits content using `RecursiveCharacterTextSplitter`.
  - Adds metadata (sections, page context, language).
  - Cleans and combines small text chunks.

---

## 📄 `UploadedFileMimic.py`

- **Class:** `UploadedFileMimic`
- **Purpose:** Mimics `UploadedFile` from Streamlit or file systems.
- **Key Methods:**
  - `read()`, `seek()`, `tell()`
  - `_guess_type()` to auto-assign MIME types
  - Stores metadata like name, size, and type

---

## 📄 `streamlit_rag_interface.py`

- **Class:** `StreamlitRAG`
- **Purpose:** Full Streamlit UI for uploading, processing, and querying multimodal documents.
- **Main Features:**
  - Tabs for upload, query, and manage vectorstores
  - File validation and vectorstore creation
  - Visual multimodal query results (images, tables, text)
  - Styled with custom HTML/CSS

---

## 📄 `VectorStoreManager.py`

- **Class:** `VectorStoreManager`
- **Purpose:** Orchestrates full lifecycle from PDF to FAISS vectorstore.
- **Key Responsibilities:**
  - Handles illegal content filtering (`FileHandler`)
  - Extracts and serializes multimodal chunks
  - Embeds chunks using `HuggingFaceEmbeddings`
  - Stores images separately as base64 references
  - Handles FAISS query and relevance scoring

---

## 📄 `Model.py`

- **Class:** `Model`
- **Purpose:** Manages LLM (LLaMA) setup and LangChain conversation chaining.
- **Key Settings:**
  - Supports GPU (CUDA) fallback
  - LangChain prompt templates
  - Streamlit session state initialization
- **Methods:**
  - `init_model()`, `init_conversation_chain()`, `check_cuda_availability()`

---

## 📄 `enhanced_console_scripts.py`

- **Functions:**
  - `enhanced_console_uploader()`: CLI for uploading PDF sets into vectorstore
  - `enhanced_console_retriever()`: CLI for querying vectorstore via terminal
- **Key Features:**
  - Reads from `settings.json`
  - Highlights removed illegal PDFs
  - Displays cache hit rates and vectorstore stats

---

## 📄 `ConfigManager.py`

- **Class:** `ConfigManager`
- **Purpose:** Provides interface to access and save app settings & user data.
- **Methods:**
  - `get_setting()`, `save_settings()`
  - `get_user()`, `save_users()`

---

## 📄 `FileHandler.py`

- **Class:** `FileHandler`
- **Purpose:** File-level operations, compliance filtering, PDF loading, and I/O.
- **Key Methods:**
  - `check_documents()` → scans for illegal content and sensitive terms
  - `get_documents_from_directory()`
  - `read_data()`, `write_data()` (with file locks)

---

Let me know if you want a PDF or DOCX version too.
---

## 📄 `VenvManager.py`

- **Class:** `VenvManager`
- **Purpose:** Manages virtual environment activation.
- **Key Methods:**
  - `activate_venv()`: Activates the virtual environment located in the project directory.
  - **Functionality:** Ensures that the environment is activated, running the virtual environment’s Python interpreter.

---

## 📄 `SettingsManager.py`

- **Class:** `SettingsManager`
- **Purpose:** Handles loading, validating, and saving settings for the system.
- **Key Features:**
  - Manages the loading of settings from a JSON file with fallback to defaults.
  - Auto-detects system capabilities (e.g., CUDA availability) and adjusts settings.
  - **Methods:** `get()`, `update()`, `save()`, `load_component_settings()`
  - **Settings Example:** Includes parameters like `chunk_size`, `language`, `batch_size`, and `device` for configuring the model.
