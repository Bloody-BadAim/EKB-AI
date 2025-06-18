from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.UploadedFileMimic import UploadedFileMimic

# 1. Maak een lijst met UploadedFileMimic objecten van echte afbeeldingsbestanden
test_image_paths = [
    r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images\image_1.png",
    r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images\image_2.png",
]
image_docs = [UploadedFileMimic(path.split("\\")[-1], open(path, "rb").read()) for path in test_image_paths]

# 2. Maak een VectorStoreManager aan
manager = VectorStoreManager()

# 3. Roep de functie aan
vectorstore = manager.process_and_embed_images(image_docs)

# 4. Controleer het resultaat
if vectorstore is not None:
    print("Vectorstore aangemaakt!")
    print("Aantal vectors:", vectorstore.index.ntotal)

    # Print de embeddings van de afbeeldingen
    for i in range(vectorstore.index.ntotal):
        embedding = vectorstore.index.reconstruct(i)
        print(f"Embedding voor afbeelding {i + 1}: {embedding}")

    # Print de metadata en inhoud van de documenten
    for i, doc in enumerate(vectorstore.docstore._dict.values()):
        print(f"Content voor afbeelding {i + 1}: {doc.page_content}, metadata: {doc.metadata}")

    # Vectorstore opslaan
    save_path = r"C:\gitlab\Semester 4\piipuurooyuu78\Data\images_vectorstore"
    vectorstore.save_local(save_path)
    print(f"Image vector store saved at: {save_path}")

    # Vectorstore opnieuw laden en controleren
    loaded_vectorstore = manager.load_vector_db(save_path, embeddings_model="sentence-transformers/all-MiniLM-L6-v2")
    print("Vectorstore opnieuw geladen!")
    print("Aantal vectors na laden:", loaded_vectorstore.index.ntotal)
    for i, doc in enumerate(loaded_vectorstore.docstore._dict.values()):
        print(f"Content na laden afbeelding {i + 1}: {doc.page_content}, metadata: {doc.metadata}")

else:
    print("Er ging iets mis bij het embedden van de afbeeldingen.")