
# 🔄 Complete Multimodal RAG Pipeline - Function Flow

## 📤 Phase 1: Document Upload & Validation

### 1.1 Entry Points

#### Streamlit Interface
```python
streamlit_rag_interface.py::CompleteStreamlitRAG.run()
└── _render_upload_tab()
    └── st.file_uploader() → uploaded_files
```

#### Console Interface
```python
enhanced_console_scripts.py::enhanced_console_uploader()
└── FileHandler.get_documents_from_directory(pdf_directory)
```

### 1.2 File Handling & Validation

- **Convert to unified format**
  - `UploadedFileMimic.__init__(name, content, type, size)`
    - `_guess_type(filename)` → MIME type detection
    - `BytesIO(content)` → In-memory file object

- **Validate files**
  - `FileHandler.check_documents(uploaded_files)`
    - `illegal_check(file_name)` → Check against `ILLEGAL_TERMS`
    - `REGEX_PATTERNS` matching → SSN, credit cards, etc.
    - ✅ Returns: `legal_files` (filtered list)

## 📊 Phase 2: Multimodal Document Processing

### 2.1 Vector Store Creation
```python
VectorStoreManager.create_vectorstore(name, pdf_files, category)
├── _format_db_name(name)
├── _setup_directories()
└── _process_files_to_enhanced_chunks(pdf_files)
```

### 2.2 Enhanced Chunk Processing
```python
VectorStoreManager._process_files_to_enhanced_chunks(pdf_files)
├── ThreadPoolExecutor(max_workers)
└── For each PDF file:
    └── DocumentProcessor.process_pdf(pdf_file)
```

### 2.3 Multimodal Content Extraction
```python
DocumentProcessor.process_pdf(pdf_file)
├── _determine_strategy(pdf_stream)
├── _extract_content(pdf_stream, strategy)
│   ├── partition_pdf() [Unstructured]
│   │   ├── extract_images_in_pdf=True
│   │   ├── extract_image_block_types=["Image", "Table"]
│   │   ├── infer_table_structure=True
│   │   └── Returns: elements
│   └── Fallbacks:
│       ├── _extract_images_pymupdf()
│       └── _extract_tables_pdfplumber()
├── _create_multimodal_chunks(elements)
│   ├── Table → _process_table_element()
│   │   ├── _parse_html_table()
│   │   └── _parse_text_table()
│   ├── Image → _process_image_element()
│   │   ├── _convert_image_element_to_base64()
│   │   └── Store in _image_data_store
│   └── Text → _clean_text()
│       ├── _fix_spaced_text()
│       └── clean_extra_whitespace()
└── _detect_language(full_text)
```

## 🔨 Phase 3: Vector Database Creation

### 3.1 Document Creation
```python
VectorStoreManager._create_enhanced_documents(chunks, db_path)
├── metadata:
│   ├── tables → _serialize_tables_enhanced()
│   ├── images → _serialize_images_enhanced()
│   └── content_quality → _assess_content_quality()
├── Optional: _create_table_summaries()
└── Document(page_content, metadata)
```

### 3.2 Embedding & FAISS Index

```python
VectorStoreManager.get_embeddings_model()
├── HuggingFaceEmbeddings
│   ├── model_name="sentence-transformers/all-MiniLM-L6-v2"
│   ├── device="cuda" or "cpu"
│   └── batch_size=128
└── _cache_embeddings(texts)
```

- **Create/Update FAISS index:**
```python
if exists(db_path):
    FAISS.load_local(db_path, embeddings_model)
    └── vectorstore.add_documents(documents)
else:
    FAISS.from_documents(documents, embeddings_model)
```

- Save:
```python
vectorstore.save_local(db_path)
```

### 3.3 Metadata & Image Storage
```python
VectorStoreManager._save_enhanced_metadata(db_path, pdf_files, chunks, start_time)
├── metadata.json → total_chunks, total_tables, total_images, languages
└── enhanced_image_data.pkl → _image_data_store
```

## 🔍 Phase 4: Query Processing

### 4.1 Query Interface

#### Streamlit
```python
CompleteStreamlitRAG._render_query_tab()
└── _perform_multimodal_search(query, top_k, content_filter, show_debug)
```

#### Console
```python
enhanced_console_retriever()
└── VectorStoreManager.query_vectorstore(path, query, top_k)
```

### 4.2 Vector Search & Retrieval
```python
VectorStoreManager.query_vectorstore()
├── FAISS.load_local(path, embeddings_model)
├── _load_image_data_store()
├── vectorstore.similarity_search_with_score(query, k)
├── For each result:
│   ├── _reconstruct_images_enhanced(metadata.images)
│   ├── _calculate_enhanced_relevance(text, query, metadata)
│   └── Build result dict
└── Returns: List[Dict]
```

## 🎨 Phase 5: Result Display

### 5.1 Streamlit Multimodal Display
```python
CompleteStreamlitRAG._display_multimodal_results()
├── Show relevance scores
├── Create tabs (Text, Tables, Images)
│   ├── _display_tables(tables)
│   │   └── st.download_button() for CSV
│   └── _display_images(images)
│       └── st.download_button() for image
```

### 5.2 Console Text Display
```python
enhanced_console_retriever()
├── Show relevance scores
├── Truncated text preview
├── Table/image presence indicator
└── Inline table/image previews
```

## 🔧 Phase 6: LLM Integration (RAG)

### 6.1 Model Initialization
```python
Model.__init__(settings)
├── check_cuda_availability()
├── init_model() → LlamaCpp
│   ├── model_path=*.gguf
│   ├── n_gpu_layers=33
│   └── streaming=True
└── initialize_SessionStates()
```

### 6.2 Conversation Chain
```python
Model.init_conversation_chain(vectorstore, llm, chat_box)
├── ChatPromptTemplate.from_template()
├── vectorstore.as_retriever()
│   ├── search_type="similarity_score_threshold"
│   ├── k=5
│   └── score_threshold=0.2
├── Chain:
│   ├── context
│   ├── prompt
│   ├── llm
│   └── StrOutputParser()
└── Returns: (chain, retriever)
```

## 📁 Supporting Functions

### Settings Management
```python
SettingsManager.__init__(settings_file)
├── _find_settings_file()
├── _load_settings()
└── _apply_intelligent_defaults()
```

### Component Settings
```python
load_component_settings(component_name, custom_settings)
└── Returns merged component config
```

### Caching & Optimization
```python
VectorStoreManager._cache_embeddings(texts)
├── _get_cache_key()
├── Check in-memory/disk cache
└── Store in cache

VectorStoreManager._deduplicate_chunks(chunks)
├── Hash deduplication
├── Cosine similarity filter
└── Multimodal content prioritization
```

## ✅ Complete Flow Summary

1. **PDF Upload** → `UploadedFileMimic`
2. **Validation** → `FileHandler.check_documents()`
3. **Process PDFs** → `DocumentProcessor.process_pdf()`
4. **Create Documents** → Enhanced metadata
5. **Generate Embeddings** → `HuggingFaceEmbeddings`
6. **Build FAISS Index** → Save vectorstore
7. **Store Images** → `.pkl` file
8. **Query Processing** → `FAISS` similarity search
9. **Reconstruct Results** → Add images, compute relevance
10. **Display Results** → Streamlit/Console
11. **LLM Generation (Optional)** → RAG pipeline
