# 🤖 Geavanceerd RAG Systeem voor Gebruikershandleidingen

Een hoogwaardig Retrieval-Augmented Generation (RAG) systeem speciaal ontworpen voor het verwerken van Nederlandse en Engelse gebruikershandleidingen, technische documentatie en PDF-documenten met geavanceerde tabel- en beeldherkenning.

## ✨ Belangrijkste Functies

### 🚀 Kernfunctionaliteiten
- **Meertalige Ondersteuning**: Native Nederlandse en Engelse verwerking met automatische vertaling
- **Geavanceerde PDF Verwerking**: Intelligente inhoudextractie met tabel- en beeldherkenning
- **Slimme Chunking**: Geoptimaliseerde tekstsegmentatie die documentstructuur behoudt
- **Hoge Prestaties**: GPU-versnelling, caching en parallelle verwerking
- **Visuele Inhoud**: Extractie en opvragen van tabellen, afbeeldingen en gestructureerde data

### 🎯 Gespecialiseerde Functies
- **Intelligente Strategieselectie**: Kiest automatisch de optimale PDF-verwerkingsstrategie
- **Taaldetectie**: Automatische taalidentificatie en inhoudnormalisatie
- **Deduplicatie**: Geavanceerde semantische deduplicatie om redundantie te verminderen
- **Kwaliteitsfiltering**: Beoordeling en filtering van inhoudkwaliteit
- **Incrementele Updates**: Voeg nieuwe documenten toe zonder volledige herverwerking

### 🖥️ Gebruikersinterfaces
- **Streamlit Webinterface**: Complete visuele interface voor uploaden, verwerken en opvragen
- **Console Scripts**: Commandoregeltools voor batchverwerking en automatisering
- **API Integratie**: Klaar voor integratie in bestaande systemen

## 🏗️ Systeemarchitectuur

```
├── src/
│   ├── core/
│   │   ├── VectorStoreManager.py    # Hoogwaardige vector store management
│   │   ├── ConfigManager.py         # Configuratie en instellingenbeheer
│   │   └── Model.py                 # LLM integratie en gespreksketens
│   ├── services/
│   │   └── DocumentProcessor.py     # Geavanceerde PDF-verwerking met tabel/beeldextractie
│   ├── data_access/
│   │   ├── FileHandler.py           # Bestandsoperaties en validatie
│   │   └── UploadedFileMimic.py     # Bestandsabstractielaag
│   └── interfaces/
│       ├── streamlit_rag_interface.py    # Complete Streamlit applicatie
│       └── enhanced_console_scripts.py  # Verbeterde commandoregeltools
```

## 🚀 Snelle Start

### Vereisten

```bash
# Python 3.8+ vereist
python --version

# Installeer systeemafhankelijkheden
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install langchain langchain-community langchain-huggingface
pip install streamlit pandas numpy scikit-learn
pip install unstructured[pdf] pdfminer.six
pip install faiss-cpu  # of faiss-gpu voor GPU-versnelling
pip install sentence-transformers
pip install beautifulsoup4 tqdm pathlib2
```

### Optie 1: Streamlit Webinterface (Aanbevolen)

```bash
# Start de complete webinterface
python src/interfaces/streamlit_rag_interface.py
streamlit run src/interfaces/streamlit_rag_interface.py
```

**Functies:**
- 📤 **Upload & Verwerken**: Sleep-en-zet PDF upload met realtime verwerking
- 🔍 **Zoeken & Opvragen**: Interactief zoeken met visuele tabel- en beeldresultaten
- 📊 **Vectorstores Beheren**: Bekijk, selecteer en beheer uw documentdatabases

### Optie 2: Console Interface

```bash
# Upload PDF's en maak vectorstore
python src/interfaces/enhanced_console_scripts.py upload

# Bevraag bestaande vectorstore
python src/interfaces/enhanced_console_scripts.py retrieve
```

### Optie 3: API Integratie

```python
from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.FileHandler import FileHandler

# Initialiseer systeem
settings = {"device": "cuda", "enable_caching": True}
vector_manager = VectorStoreManager(settings)
file_handler = FileHandler()

# Verwerk PDF's
pdf_files = file_handler.get_documents_from_directory("pad/naar/pdfs")
db_path = vector_manager.create_vectorstore("mijn_handleidingen", pdf_files)

# Bevraag documenten
results = vector_manager.query_vectorstore(
    path=db_path,
    query="Hoe installeer ik de software?",
    top_k=5,
    auto_translate=True
)
```

## ⚙️ Configuratie

### Instellingenbestand (`settings.json`)

Het systeem gebruikt een uitgebreid configuratiebestand met geoptimaliseerde standaardwaarden:

```json
{
  "// Kernverwerking": "",
  "chunk_size": 1024,
  "chunk_overlap": 200,
  "device": "cuda",
  "batch_size": 128,
  
  "// Inhoudextractie": "",
  "include_tables": true,
  "include_images": true,
  "include_headers": true,
  
  "// Prestaties": "",
  "enable_caching": true,
  "enable_deduplication": true,
  "max_workers": 8,
  
  "// Kwaliteit": "",
  "quality_threshold": 0.7,
  "similarity_threshold": 0.95
}
```

### Belangrijke Configuratieopties

| Instelling | Beschrijving | Standaard |
|------------|--------------|-----------|
| `device` | Verwerkingsapparaat (cpu/cuda) | "cuda" |
| `chunk_size` | Tekstchunkgrootte voor embedding | 1024 |
| `enable_caching` | Schakel intelligente caching in | true |
| `include_tables` | Extracteer tabelinhoud | true |
| `include_images` | Extracteer afbeeldingsbeschrijvingen | true |
| `auto_detect_language` | Automatische taaldetectie | true |
| `quality_threshold` | Minimale inhoudkwaliteitscore | 0.7 |

## 🔍 Geavanceerd Gebruik

### Meertalige Bevragingen

```python
# Nederlandse vraag met automatische vertaling
results = vector_manager.query_vectorstore(
    path=db_path,
    query="Wat zijn de systeemvereisten?",
    auto_translate=True
)

# Engelse vraag met taalfiltering
results = vector_manager.query_vectorstore(
    path=db_path,
    query="How to configure network settings?",
    language_filter="en"
)
```

### Tabel- en Beeldextractie

```python
# Bevraag specifiek voor tabellen
results = vector_manager.query_vectorstore(
    path=db_path,
    query="toon configuratietabellen",
    top_k=10
)

# Controleer op gestructureerde inhoud
for result in results:
    if result.get('has_tables'):
        tables = result.get('tables', [])
        for table in tables:
            print(f"Tabel: {table['headers']}")
            print(f"Rijen: {len(table['rows'])}")
```

### Batchverwerking

```python
# Verwerk meerdere mappen
directories = ["handleidingen/", "gidsen/", "technische_docs/"]
for directory in directories:
    pdf_files = file_handler.get_documents_from_directory(directory)
    db_path = vector_manager.create_vectorstore(
        name=f"docs_{directory.replace('/', '_')}",
        pdf_files=pdf_files,
        category="gebruikershandleidingen"
    )
```

### Prestatie-optimalisatie

```python
# Hoge prestatie-instellingen voor grote datasets
settings = {
    "device": "cuda",
    "batch_size": 256,  # Grotere batches voor GPU
    "enable_caching": True,
    "max_workers": 16,  # Meer parallelle workers
    "enable_deduplication": True,
    "quality_threshold": 0.8  # Hogere kwaliteitsfiltering
}

vector_manager = VectorStoreManager(settings)
```

## 📊 Prestatiefuncties

### Intelligente Caching
- **Geheugencache**: Snelle toegang tot recent gebruikte embeddings
- **Schijfcache**: Persistente opslag van verwerkte inhoud
- **Cache Hit Rates**: Meestal 70-90% bij herhaalde operaties

### GPU-versnelling
- **CUDA Ondersteuning**: Automatische GPU-detectie en -gebruik
- **Batchverwerking**: Geoptimaliseerde batchgroottes voor verschillende hardware
- **Geheugenbeheer**: Efficiënt GPU-geheugengebruik

### Kwaliteitsmetrieken
- **Inhoudkwaliteitsscore**: Automatische beoordeling van geëxtraheerde inhoud
- **Relevantierangschikking**: Geavanceerde scoring voor zoekresultaten
- **Taalbetrouwbaarheid**: Detectiebetrouwbaarheid voor meertalige inhoud

## 🧪 Testen

### Voer Unit Tests Uit

```bash
# Voer alle tests uit
python -m pytest tests/

# Voer specifiek testbestand uit
python -m pytest tests/test_vectorstore_manager.py -v

# Voer uit met coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Testdekkingsgebieden
- ✅ Documentverwerking en -extractie
- ✅ Vector store creatie en beheer
- ✅ Meertalige vraagverwerking
- ✅ Tabel- en beeldextractie
- ✅ Configuratiebeheer
- ✅ Foutafhandeling en randgevallen

## 🔧 Probleemoplossing

### Veelvoorkomende Problemen

**CUDA Onvoldoende Geheugen**
```python
# Verklein batchgrootte
settings["batch_size"] = 32
settings["max_workers"] = 4
```

**PDF Verwerkingsfouten**
```bash
# Controleer PDF-bestandsintegriteit
python -c "
import PyPDF2
with open('probleem.pdf', 'rb') as f:
    reader = PyPDF2.PdfReader(f)
    print(f'Paginas: {len(reader.pages)}')
"
```

**Lage Kwaliteit Extractie**
```python
# Verlaag kwaliteitsdrempel
settings["quality_threshold"] = 0.5
# Schakel alle inhoudstypen in
settings["include_tables"] = True
settings["include_images"] = True
```

### Prestatietips

1. **Gebruik GPU**: Zorg dat CUDA correct is geïnstalleerd
2. **Schakel Caching In**: Versnelt herhaalde operaties aanzienlijk
3. **Optimaliseer Batchgrootte**: Balans tussen geheugengebruik en snelheid
4. **Kwaliteitsfiltering**: Gebruik geschikte kwaliteitsdrempels
5. **Incrementele Updates**: Voeg nieuwe documenten toe aan bestaande vectorstores

## 📈 Systeemvereisten

### Minimale Vereisten
- **CPU**: 4 cores, 8GB RAM
- **Opslag**: 10GB vrije ruimte
- **Python**: 3.8+

### Aanbevolen Vereisten
- **GPU**: NVIDIA GPU met 8GB+ VRAM
- **CPU**: 8+ cores, 16GB+ RAM
- **Opslag**: SSD met 50GB+ vrije ruimte
- **Python**: 3.9+

### Prestatiebenchmarks

| Datasetgrootte | Verwerkingstijd | Vraagtijd | Opslag |
|----------------|-----------------|-----------|---------|
| 10 PDF's (100MB) | 2-5 minuten | <1 seconde | 50MB |
| 100 PDF's (1GB) | 20-30 minuten | <1 seconde | 500MB |
| 1000 PDF's (10GB) | 3-5 uur | <2 seconden | 5GB |

## 🤝 Bijdragen

We verwelkomen bijdragen! Zie onze bijdragerichtlijnen:

1. **Fork de repository**
2. **Maak een feature branch**: `git checkout -b feature/geweldige-functie`
3. **Maak wijzigingen en voeg tests toe**
4. **Voer de testsuite uit**: `python -m pytest`
5. **Dien een pull request in**

### Ontwikkelingssetup

```bash
# Kloon de repository
git clone https://github.com/jouwnaam/rag-systeem.git
cd rag-systeem

# Maak virtuele omgeving
python -m venv myenv
source myenv/bin/activate  # Op Windows: myenv\Scripts\activate

# Installeer ontwikkelingsafhankelijkheden
pip install -r requirements-dev.txt

# Installeer pre-commit hooks
pre-commit install
```

## 📝 Licentie

Dit project is gelicentieerd onder de MIT-licentie - zie het [LICENSE](LICENSE) bestand voor details.

## 🙏 Dankbetuigingen

- **LangChain**: Voor het uitstekende RAG-framework
- **Unstructured**: Voor geavanceerde PDF-verwerkingsmogelijkheden
- **FAISS**: Voor efficiënte vector-gelijkeniszoekactie
- **Streamlit**: Voor de prachtige webinterface
- **HuggingFace**: Voor embedding-modellen en transformers

## 📞 Ondersteuning

- **Documentatie**: [Wiki](https://github.com/jouwnaam/rag-systeem/wiki)
- **Problemen**: [GitHub Issues](https://github.com/jouwnaam/rag-systeem/issues)
- **Discussies**: [GitHub Discussions](https://github.com/jouwnaam/rag-systeem/discussions)
- **E-mail**: ondersteuning@jouwbedrijf.com

---

**Gemaakt met ❤️ voor de Nederlandse en Engelse technische documentatiegemeenschap**