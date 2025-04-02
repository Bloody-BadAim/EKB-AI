# Onderzoek naar het extracten van afbeeldingen uit PDF's

## Inleiding
Dit onderzoek richt zich op de beste methoden om afbeeldingen te integreren in een chatbot die gebruikmaakt van een vectorstore voor het ophalen van tekstuele informatie. Er wordt gekeken naar verschillende bibliotheken voor beeldextractie uit PDF-bestanden, methoden om afbeeldingen op te slaan in een vectorstore en het gebruik van embeddings om afbeeldingen en tekst efficiënt te koppelen.

## 1. Vergelijking van bibliotheken voor het extracten van afbeeldingen uit PDF's

| Bibliotheek | Functionaliteit | Voordelen | Nadelen |
| --- | --- | --- | --- |
| **pdfplumber** | Extractie van tekst, afbeeldingen en tabellen uit PDF's | - Kan afbeeldingen en tekst apart extracten<br>- Ondersteunt complexe PDF-layouts<br>- Geschikt voor OCR-verwerking van gescande documenten | - Langzamer dan gespecialiseerde bibliotheken zoals pdf2image voor beeldextractie |
| **pdf2image** | Converteert PDF-pagina’s naar afbeeldingen (PNG, JPEG) | - Snelle en efficiënte extractie van afbeeldingen<br>- Hoge resolutie mogelijk | - Converteert de hele pagina, niet alleen de ingesloten afbeeldingen |
| **PyMuPDF (fitz)** | Extractie van tekst, afbeeldingen en metadata | - Snelle en efficiënte extractie van afbeeldingen<br>- Ondersteunt vectorafbeeldingen | - Geen OCR-functionaliteit |
| **pdfminer.six** | Extractie van tekst en basisstructuur uit PDF's | - Goede ondersteuning voor gestructureerde tekst | - Geen ingebouwde beeldextractie |
| **Tesseract OCR** (voor OCR op afbeeldingen) | OCR op gescande PDF's en afbeeldingen | - Herkent tekst in afbeeldingen<br>- Ondersteunt meerdere talen | - Kan fouten maken bij slechte beeldkwaliteit |

### **Aanbevolen aanpak:**  
Gebruik **pdfplumber** of **PyMuPDF** voor het extracten van afbeeldingen, eventueel gecombineerd met **Tesseract OCR** als de PDF gescande tekst bevat.  
[Bron](https://pradeepundefned.medium.com/a-comparison-of-python-libraries-for-pdf-data-extraction-for-text-images-and-tables-c75e5dbcfef8?utm_source=chatgpt.com)

---

## 2. Opslag en gebruik van afbeeldingen in de vectorstore

### 2.1 Methode 1: Afbeelding gebruiken als metadata bij tekst-chunks
Sla de afbeelding extern op en koppel de URL als metadata aan tekst-chunks.

**Voordelen:**
- Gemakkelijk te implementeren
- Efficiënt voor tekst zoekopdrachten

**Nadelen:**
- Minder geschikt als gebruikers specifiek naar afbeeldingen zoeken

### 2.2 Methode 2: Afbeelding als losse vector-chunks
Maak afbeeldings-embeddings en sla deze op als losse items in de vectorstore.

**Voordelen:**
- Maakt afbeelding zoekopdrachten mogelijk

**Nadelen:**
- Complexer te implementeren

### 2.3 Methode 3: Hybride aanpak
Combineer de voordelen van beide methoden: afbeeldingen worden apart opgeslagen en als metadata bij de tekst opgeslagen.

**Voordelen:**
- Beste gebruikerservaring
- Zowel tekst- als afbeelding zoekopdrachten mogelijk

**Nadelen:**
- Vereist meer opslag en beheer

---

## 3. Gebruik van embeddings voor afbeeldingen en tekst

Embeddings zetten tekst en afbeeldingen om in vectoren, waardoor een chatbot efficiënt kan zoeken naar relevante informatie.

| Type Embedding | Hoe het werkt | Gebruik in chatbot |
| --- | --- | --- |
| **Tekst-embeddings** (bijv. OpenAI, HuggingFace) | Zet tekst om in vectoren om betekenis te begrijpen. | Zoekt relevante tekst-chunks op basis van de vraag van de gebruiker. |
| **Afbeeldings-embeddings** (bijv. OpenAI CLIP, DeepAI) | Zet afbeeldingen om in vectoren om inhoud te begrijpen. | Maakt het mogelijk om op basis van een beschrijving een relevante afbeelding te vinden. |
| **Multimodale embeddings** (bijv. CLIP) | Combineert tekst- en afbeeldingsrepresentaties in dezelfde vectorruimte. | Laat de chatbot zowel tekst als beeld tegelijk begrijpen en matchen. |

### Bronnen:
- [Hoe embeddings werken](https://medium.com/henkel-data-and-analytics/embeddings-demystified-how-to-use-text-embeddings-and-vector-stores-for-search-visualization-and-10540e4636f7?utm_source=chatgpt.com)
- [De rol van embeddings in chatbots](https://www.docomatic.ai/blog/chatbots/role-of-embedding-in-chatbots/?utm_source=chatgpt.com)
- [Hoe werken word embeddings?](https://semaphoreci.com/blog/word-embeddings?utm_source=chatgpt.com)

---

## **Conclusie**
Voor een chatbot die PDF-bestanden verwerkt en afbeeldingen moet weergeven, wordt het volgende aanbevolen:

1. **Gebruik pdfplumber of PyMuPDF voor het extracten van afbeeldingen.**  
   [Bron](https://pradeepundefned.medium.com/a-comparison-of-python-libraries-for-pdf-data-extraction-for-text-images-and-tables-c75e5dbcfef8?utm_source=chatgpt.com)
2. **Opslag:** Gebruik een hybride methode waarbij afbeeldingen zowel als metadata bij tekst-chunks worden opgeslagen als aparte vector-chunks.
3. **Embeddings:** Gebruik CLIP of een vergelijkbare multimodale embeddings-oplossing om zowel tekst- als afbeeldingszoekopdrachten te ondersteunen.  
   [Bron](https://medium.com/henkel-data-and-analytics/embeddings-demystified-how-to-use-text-embeddings-and-vector-stores-for-search-visualization-and-10540e4636f7?utm_source=chatgpt.com)

---

## **Aanbevelingen**
- Gebruik een combinatie van **tekst- en afbeeldings-embeddings** om de chatbot zowel tekst als beeld te laten begrijpen en matchen.
- Pas een **hybride opslagmethode** toe om zowel tekst- als afbeeldingszoekopdrachten te ondersteunen.
- Implementeer **multimodale embeddings** om de chatbot in staat te stellen zowel tekst als beeld effectief te verwerken.
