
# Initialize VectorStoreManager and embeddings model
from src.core import VectorStoreManager

settings = {
    "embeddings model files": "D:\\Datascience\\Chatbot\\Models\\embeddings_models",
    "database directory path": "D:\\Datascience\\Chatbot\\Code\\pdf--faiss-databases",
    "embeddings name": "sentence-transformers/all-MiniLM-L6-v2",
    "nr of workers": 1,
}
manager = VectorStoreManager(settings=settings)
embeddings_model_instance = HuggingFaceEmbeddings(model_name=settings["embeddings name"])

# Mock image data (base64 strings)
sample_images = [
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA...",
    "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAAAAAA..."
]

# Process and embed images
image_chunks = [f"Image: {img.split(',')[1]}" for img in sample_images]  # Extract base64 part
image_vectorstore = manager.create_vectorstore_from_chunks(image_chunks, embeddings_model_instance)

# Test if embeddings were created
if image_vectorstore is not None:
    print("Image embedding works! Vector store created successfully.")

    # Retrieve and display embeddings
    for i in range(image_vectorstore.index.ntotal):
        embedding = image_vectorstore.index.reconstruct(i)
        print(f"Embedding for Image {i + 1}: {embedding}")
else:
    print("Image embedding failed.")

# Save the image vector store
save_path = r"C:\Users\Micha\Documents\School\AI Minor\Project\piipuurooyuu78\Data\image_vectorstore"
image_vectorstore.save_local(save_path)
print(f"Image vector store saved at: {save_path}")

# Load the vector store
loaded_vectorstore = manager.load_vector_db(save_path, embeddings_model=settings["embeddings name"])

# Retrieve and display image content
for i, doc in enumerate(loaded_vectorstore.docstore._dict.values()):
    print(f"Content for Image {i + 1}:\n{doc.page_content}\n")