# 🤖 Advanced RAG System for User Manuals

A high-performance Retrieval-Augmented Generation (RAG) system specifically designed for processing Dutch and English user manuals, technical documentation, and PDF documents with advanced table and image extraction capabilities.

## ✨ Key Features

### 🚀 Core Capabilities
- **Multi-language Support**: Native Dutch and English processing with auto-translation
- **Advanced PDF Processing**: Intelligent content extraction with table and image recognition
- **Smart Chunking**: Optimized text segmentation preserving document structure
- **High Performance**: GPU acceleration, caching, and parallel processing
- **Visual Content**: Extract and query tables, images, and structured data

### 🎯 Specialized Features
- **Intelligent Strategy Selection**: Automatically chooses optimal PDF processing strategy
- **Language Detection**: Automatic language identification and content normalization
- **Deduplication**: Advanced semantic deduplication to reduce redundancy
- **Quality Filtering**: Content quality assessment and filtering
- **Incremental Updates**: Add new documents without full reprocessing

### 🖥️ User Interfaces
- **Streamlit Web Interface**: Complete visual interface for upload, processing, and querying
- **Console Scripts**: Command-line tools for batch processing and automation
- **API Integration**: Ready for integration into existing systems

## 🏗️ System Architecture

```
├── src/
│   ├── core/
│   │   ├── VectorStoreManager.py    # High-performance vector store management
│   │   ├── ConfigManager.py         # Configuration and settings management
│   │   └── Model.py                 # LLM integration and conversation chains
│   ├── services/
│   │   └── DocumentProcessor.py     # Advanced PDF processing with table/image extraction
│   ├── data_access/
│   │   ├── FileHandler.py           # File operations and validation
│   │   └── UploadedFileMimic.py     # File abstraction layer
│   └── interfaces/
│       ├── streamlit_rag_interface.py    # Complete Streamlit application
│       └── enhanced_console_scripts.py  # Enhanced command-line tools
```

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.8+ required
python --version

# Install system dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install langchain langchain-community langchain-huggingface
pip install streamlit pandas numpy scikit-learn
pip install unstructured[pdf] pdfminer.six
pip install faiss-cpu  # or faiss-gpu for GPU acceleration
pip install sentence-transformers
pip install beautifulsoup4 tqdm pathlib2
```

### Option 1: Streamlit Web Interface (Recommended)

```bash
# Launch the complete web interface
python src/interfaces/streamlit_rag_interface.py
streamlit run src/interfaces/streamlit_rag_interface.py
```

**Features:**
- 📤 **Upload & Process**: Drag-and-drop PDF upload with real-time processing
- 🔍 **Query & Search**: Interactive search with visual table and image results
- 📊 **Manage Vectorstores**: View, select, and manage your document databases

### Option 2: Console Interface

```bash
# Upload PDFs and create vectorstore
python src/interfaces/enhanced_console_scripts.py upload

# Query existing vectorstore
python src/interfaces/enhanced_console_scripts.py retrieve
```

### Option 3: API Integration

```python
from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.FileHandler import FileHandler

# Initialize system
settings = {"device": "cuda", "enable_caching": True}
vector_manager = VectorStoreManager(settings)
file_handler = FileHandler()

# Process PDFs
pdf_files = file_handler.get_documents_from_directory("path/to/pdfs")
db_path = vector_manager.create_vectorstore("my_manuals", pdf_files)

# Query documents
results = vector_manager.query_vectorstore(
    path=db_path,
    query="Hoe installeer ik de software?",
    top_k=5,
    auto_translate=True
)
```

## ⚙️ Configuration

### Settings File (`settings.json`)

The system uses a comprehensive configuration file with optimized defaults:

```json
{
  "// Core Processing": "",
  "chunk_size": 1024,
  "chunk_overlap": 200,
  "device": "cuda",
  "batch_size": 128,
  
  "// Content Extraction": "",
  "include_tables": true,
  "include_images": true,
  "include_headers": true,
  
  "// Performance": "",
  "enable_caching": true,
  "enable_deduplication": true,
  "max_workers": 8,
  
  "// Quality": "",
  "quality_threshold": 0.7,
  "similarity_threshold": 0.95
}
```

### Key Configuration Options

| Setting | Description | Default |
|---------|-------------|---------|
| `device` | Processing device (cpu/cuda) | "cuda" |
| `chunk_size` | Text chunk size for embedding | 1024 |
| `enable_caching` | Enable intelligent caching | true |
| `include_tables` | Extract table content | true |
| `include_images` | Extract image descriptions | true |
| `auto_detect_language` | Automatic language detection | true |
| `quality_threshold` | Minimum content quality score | 0.7 |

## 🔍 Advanced Usage

### Multi-language Querying

```python
# Dutch query with auto-translation
results = vector_manager.query_vectorstore(
    path=db_path,
    query="Wat zijn de systeemvereisten?",
    auto_translate=True
)

# English query with language filtering
results = vector_manager.query_vectorstore(
    path=db_path,
    query="How to configure network settings?",
    language_filter="en"
)
```

### Table and Image Extraction

```python
# Query specifically for tables
results = vector_manager.query_vectorstore(
    path=db_path,
    query="show configuration tables",
    top_k=10
)

# Check for structured content
for result in results:
    if result.get('has_tables'):
        tables = result.get('tables', [])
        for table in tables:
            print(f"Table: {table['headers']}")
            print(f"Rows: {len(table['rows'])}")
```

### Batch Processing

```python
# Process multiple directories
directories = ["manuals/", "guides/", "technical_docs/"]
for directory in directories:
    pdf_files = file_handler.get_documents_from_directory(directory)
    db_path = vector_manager.create_vectorstore(
        name=f"docs_{directory.replace('/', '_')}",
        pdf_files=pdf_files,
        category="user_manuals"
    )
```

### Performance Optimization

```python
# High-performance settings for large datasets
settings = {
    "device": "cuda",
    "batch_size": 256,  # Larger batches for GPU
    "enable_caching": True,
    "max_workers": 16,  # More parallel workers
    "enable_deduplication": True,
    "quality_threshold": 0.8  # Higher quality filtering
}

vector_manager = VectorStoreManager(settings)
```

## 📊 Performance Features

### Intelligent Caching
- **Memory Cache**: Fast access to recently used embeddings
- **Disk Cache**: Persistent storage of processed content
- **Cache Hit Rates**: Typically 70-90% on repeated operations

### GPU Acceleration
- **CUDA Support**: Automatic GPU detection and utilization
- **Batch Processing**: Optimized batch sizes for different hardware
- **Memory Management**: Efficient GPU memory usage

### Quality Metrics
- **Content Quality Scoring**: Automatic assessment of extracted content
- **Relevance Ranking**: Advanced scoring for search results
- **Language Confidence**: Detection confidence for multilingual content

## 🧪 Testing

### Run Unit Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_vectorstore_manager.py -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Test Coverage Areas
- ✅ Document processing and extraction
- ✅ Vector store creation and management
- ✅ Multi-language query processing
- ✅ Table and image extraction
- ✅ Configuration management
- ✅ Error handling and edge cases

## 🔧 Troubleshooting

### Common Issues

**CUDA Out of Memory**
```python
# Reduce batch size
settings["batch_size"] = 32
settings["max_workers"] = 4
```

**PDF Processing Errors**
```bash
# Check PDF file integrity
python -c "
import PyPDF2
with open('problem.pdf', 'rb') as f:
    reader = PyPDF2.PdfReader(f)
    print(f'Pages: {len(reader.pages)}')
"
```

**Low Quality Extraction**
```python
# Lower quality threshold
settings["quality_threshold"] = 0.5
# Enable all content types
settings["include_tables"] = True
settings["include_images"] = True
```

### Performance Tips

1. **Use GPU**: Ensure CUDA is properly installed
2. **Enable Caching**: Significantly speeds up repeated operations
3. **Optimize Batch Size**: Balance between memory usage and speed
4. **Quality Filtering**: Use appropriate quality thresholds
5. **Incremental Updates**: Add new documents to existing vectorstores

## 📈 System Requirements

### Minimum Requirements
- **CPU**: 4 cores, 8GB RAM
- **Storage**: 10GB free space
- **Python**: 3.8+

### Recommended Requirements
- **GPU**: NVIDIA GPU with 8GB+ VRAM
- **CPU**: 8+ cores, 16GB+ RAM
- **Storage**: SSD with 50GB+ free space
- **Python**: 3.9+

### Performance Benchmarks

| Dataset Size | Processing Time | Query Time | Storage |
|--------------|----------------|------------|---------|
| 10 PDFs (100MB) | 2-5 minutes | <1 second | 50MB |
| 100 PDFs (1GB) | 20-30 minutes | <1 second | 500MB |
| 1000 PDFs (10GB) | 3-5 hours | <2 seconds | 5GB |

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make changes and add tests**
4. **Run the test suite**: `python -m pytest`
5. **Submit a pull request**

### Development Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-system.git
cd rag-system

# Create virtual environment
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate

# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **LangChain**: For the excellent RAG framework
- **Unstructured**: For advanced PDF processing capabilities
- **FAISS**: For efficient vector similarity search
- **Streamlit**: For the beautiful web interface
- **HuggingFace**: For embedding models and transformers

## 📞 Support

- **Documentation**: [Wiki](https://github.com/yourusername/rag-system/wiki)
- **Issues**: [GitHub Issues](https://github.com/yourusername/rag-system/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/rag-system/discussions)
- **Email**: support@yourcompany.com

---

**Made with ❤️ for the Dutch and English technical documentation community**