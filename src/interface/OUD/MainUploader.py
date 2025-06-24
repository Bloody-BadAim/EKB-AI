import streamlit as st
import logging
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from src.core.VectorStoreManager import VectorStoreManager
from src.test.AppUserManagement import AppUserManagement
from src.test.AppSettings import AppSettings
from src.test.AppUploader import AppUploader

# Path to save vector store
VECTOR_STORE_PATH = r"D:\Datascience\Chatbot\Code\pdf--faiss-databases"

logger = logging.getLogger(__name__)

def main():
    try:
        st.set_page_config(page_title="RAG Pipeline Uploader", page_icon="📄")
        settingsapp = AppSettings()
        settingsapp.exist_settings()
        appusermanagement = AppUserManagement()
        appuploader = AppUploader()
        # Initialize session states
        appusermanagement.initialize_session_states()
        appuploader.initialize_SessionStates()

        # RAG pipeline components
        embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store_manager = VectorStoreManager()

        if st.session_state.logged_in["current_screen"] == "login":
            appusermanagement.login_screen()
        elif st.session_state.logged_in["current_screen"] == "settings":
            settingsapp.settings_screen()
        elif st.session_state.logged_in["current_screen"] == "uploader":
            appuploader.Upload_section()

            # Process uploaded files
            if st.session_state.uploaded_files:
                st.subheader("Processing Uploaded Files")
                for uploaded_file in st.session_state.uploaded_files:
                    try:
                        with st.spinner(f"Processing {uploaded_file.name}..."):
                            # Load and split PDF
                            loader = PyPDFLoader(uploaded_file)
                            documents = loader.load()
                            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                            chunks = text_splitter.split_documents(documents)

                            # Vectorize and save to vector store
                            vector_store = FAISS.from_documents(chunks, embeddings_model)
                            vector_store_manager.save_vector_db(vector_store, VECTOR_STORE_PATH)
                            st.success(f"Processed and saved {uploaded_file.name} to vector store.")
                    except Exception as e:
                        logger.exception(f"Exception while processing {uploaded_file.name}")
                        st.error(f"Error processing {uploaded_file.name}: {e}")

            # Display saved vector stores
            appuploader.Saved_vectorstores_section()
            if st.button("Query Vector Store"):
                query = st.text_input("Enter your query:")
                if query:
                    try:
                        with st.spinner("Retrieving relevant documents..."):
                            loaded_vector_store = vector_store_manager.load_vector_db(VECTOR_STORE_PATH, embeddings_model)
                            results = loaded_vector_store.similarity_search(query, k=5)
                            st.write("Top Results:")
                            for i, result in enumerate(results):
                                st.write(f"**Result {i + 1}:** {result.page_content}")
                    except Exception as e:
                        logger.exception("Exception during vector store query")
                        st.error(f"Error during query: {e}")

        st.write(st.session_state)
    except Exception as e:
        logger.exception("Exception in main()")
        st.error(f"Critical error: {e}")

if __name__ == '__main__':
    main()