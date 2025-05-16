from src.core.VectorStoreManager import VectorStoreManager
from src.services.DocumentProcessor import DocumentProcessor
from langchain.embeddings import HuggingFaceEmbeddings
import io

manager = VectorStoreManager()
processor = DocumentProcessor()

pdf_path = "../../Data/AttentionIsAllYouNeed.pdf"
with open(pdf_path, "rb") as f:
    pdf_file = io.BytesIO(f.read())

chunks = processor.extract_chunks_with_unstructured(pdf_file)


embeddings_model_instance = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


sample_tables = processor.extract_tables_with_unstructured(chunks)

# Process and embed tables
table_vectorstore = manager.process_and_embed_tables(sample_tables, embeddings_model_instance)

# Test if embeddings were created
if table_vectorstore is not None:
    print("Table embedding works! Vector store created successfully.")

    # Retrieve and display embeddings
    for i in range(table_vectorstore.index.ntotal):
        embedding = table_vectorstore.index.reconstruct(i)
        print(f"Embedding for Table {i + 1}: {embedding}")
else:
    print("Table embedding failed.")

# Save the table vector store
save_path = r"C:\Users\Micha\Documents\School\AI Minor\Project\piipuurooyuu78\Data"
table_vectorstore.save_local(save_path)
print(f"Table vector store saved at: {save_path}")



# Path to the saved vector store
save_path = r"C:\Users\Micha\Documents\School\AI Minor\Project\piipuurooyuu78\Data"

# Load the vector store
manager = VectorStoreManager()
embeddings_model_instance = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
loaded_vectorstore = manager.load_vector_db(save_path, embeddings_model="sentence-transformers/all-MiniLM-L6-v2")

# Retrieve and display table content
for i, doc in enumerate(loaded_vectorstore.docstore._dict.values()):
    print(f"Content for Table {i + 1}:\n{doc.page_content}\n")