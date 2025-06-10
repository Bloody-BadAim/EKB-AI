# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:24:34 2025

@author: JasperV
"""

import os
import re
import gc
import json
import pickle
import datetime
import shutil
import streamlit as st
from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
from torch import cuda
from tqdm import tqdm
from typing import List, Dict, Any, Optional, Union, Set, Tuple

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.data_access.FileHandler import FileHandler


class VectorStoreManager:
    """
    Manages vector stores for RAG pipelines.
    
    This class handles the creation, loading, deletion, and updating of vector stores
    using FAISS as the backend. It processes PDF files to extract text, tables, and images,
    creates embeddings, and stores them in a searchable format.
    """

    def __init__(self, settings=None):
        # Default settings
        self.default_settings = {
            "embeddings_model_path": "sentence-transformers/all-MiniLM-L6-v2",
            "database_directory": "pdf--faiss-databases",
            "device": "cuda" if cuda.is_available() else "cpu",
            "batch_size": 32,
            "normalize_embeddings": True,
            "max_workers": 4,
        }

        # If custom settings are provided, update the default settings
        if settings is not None:
            self.settings = {**self.default_settings, **settings}
        else:
            self.settings = self.default_settings
            
        # Initialize dependencies
        self.document_processor = DocumentProcessor(settings)
        self.file_handler = FileHandler()
        
        # Make sure the database directory exists
        os.makedirs(self.settings["database_directory"], exist_ok=True)

    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        """
        Initialize and return the embeddings model.
        
        Returns:
            Initialized HuggingFaceEmbeddings instance
        """
        return HuggingFaceEmbeddings(
            model_name=self.settings["embeddings_model_path"],
            model_kwargs={"device": self.settings["device"]},
            encode_kwargs={
                "batch_size": self.settings["batch_size"],
                "normalize_embeddings": self.settings["normalize_embeddings"]
            }
        )

    def create_vectorstore(self, name: str, pdf_files: List[UploadedFileMimic], 
                          category: str = "default") -> str:
        """
        Process PDF files and create a vector store.
        
        Args:
            name: Name for the vector store
            pdf_files: List of PDF files to process
            category: Category to organize vector stores (defaults to "default")
            
        Returns:
            Path to the created vector store
        """
        print(f"Creating vector store: {name}")
        
        # Format database name with timestamp and model info
        db_name = self._format_db_name(name)
        
        # Create database path
        category_path = os.path.join(self.settings["database_directory"], category)
        os.makedirs(category_path, exist_ok=True)
        db_path = os.path.join(category_path, db_name)
        
        # Check if database already exists
        if os.path.exists(db_path):
            print(f"Database {db_path} already exists. Will update it with new files.")
            
            # Get names of files already in the database
            existing_files = self._get_processed_files(db_path)
            
            # Filter out files that are already in the database
            new_files = [f for f in pdf_files if f.name not in existing_files]
            
            if not new_files:
                print("All files are already in the database. No new files to process.")
                return db_path
            
            # Load existing database
            vector_store = self.load_vectorstore(db_path)
            
            # Process new files
            return self._process_files_and_update_vectorstore(new_files, vector_store, db_path)
        else:
            # Create new database
            return self._process_files_and_create_vectorstore(pdf_files, db_path)
    
    def _format_db_name(self, name: str) -> str:
        """
        Format the database name with timestamp and model info.
        
        Args:
            name: Base name for the database
            
        Returns:
            Formatted database name
        """
        # Clean name for filesystem
        name = re.sub(r'[^\w\-\.]', '_', name)
        
        # Add date
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
        
        # Add model info (simplified name)
        model_name = self.settings["embeddings_model_path"].split('/')[-1]
        
        return f"{name}_{date_str}_{model_name}"
    
    def _get_processed_files(self, db_path: str) -> Set[str]:
        """
        Get names of files that are already processed in the database.
        
        Args:
            db_path: Path to the vector store
            
        Returns:
            Set of processed file names
        """
        metadata_path = os.path.join(db_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                return set(metadata.get("processed_files", []))
        return set()
    
    def _update_processed_files(self, db_path: str, file_names: List[str]) -> None:
        """
        Update the metadata of processed files.
        
        Args:
            db_path: Path to the vector store
            file_names: Names of processed files to add
        """
        metadata_path = os.path.join(db_path, "metadata.json")
        metadata = {}
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        processed_files = set(metadata.get("processed_files", []))
        processed_files.update(file_names)
        
        metadata["processed_files"] = list(processed_files)
        metadata["last_updated"] = datetime.datetime.now().isoformat()
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _process_files_and_create_vectorstore(self, pdf_files: List[UploadedFileMimic], 
                                             db_path: str) -> str:
        """
        Process PDF files and create a new vector store.
        
        Args:
            pdf_files: List of PDF files to process
            db_path: Path where to save the vector store
            
        Returns:
            Path to the created vector store
        """
        # Process PDFs
        processed_results = self.document_processor.process_multiple_pdfs(pdf_files)
        
        # Prepare documents for embedding
        chunked_docs = self.document_processor.prepare_documents_for_embedding(processed_results)
        
        # Initialize embeddings model
        embeddings_model = self.get_embeddings_model()
        
        # Create vector store
        documents = [
            Document(page_content=chunk["text"], metadata=chunk["metadata"])
            for chunk in chunked_docs
        ]
        
        # Create vector store
        if documents:
            vector_store = FAISS.from_documents(documents, embeddings_model)
            
            # Save vector store
            os.makedirs(db_path, exist_ok=True)
            vector_store.save_local(db_path)
            
            # Save metadata
            self._update_processed_files(db_path, [pdf.name for pdf in pdf_files])
            
            print(f"Vector store created with {len(documents)} chunks at {db_path}")
            return db_path
        else:
            print("No documents to process.")
            return ""
    
    def _process_files_and_update_vectorstore(self, pdf_files: List[UploadedFileMimic], 
                                             vector_store: FAISS, db_path: str) -> str:
        """
        Process PDF files and update an existing vector store.
        
        Args:
            pdf_files: List of PDF files to process
            vector_store: Existing vector store to update
            db_path: Path where to save the updated vector store
            
        Returns:
            Path to the updated vector store
        """
        # Process PDFs
        processed_results = self.document_processor.process_multiple_pdfs(pdf_files)
        
        # Prepare documents for embedding
        chunked_docs = self.document_processor.prepare_documents_for_embedding(processed_results)
        
        # Create documents
        documents = [
            Document(page_content=chunk["text"], metadata=chunk["metadata"])
            for chunk in chunked_docs
        ]
        
        # Update vector store
        if documents:
            vector_store.add_documents(documents)
            
            # Save vector store
            vector_store.save_local(db_path)
            
            # Save metadata
            self._update_processed_files(db_path, [pdf.name for pdf in pdf_files])
            
            print(f"Vector store updated with {len(documents)} new chunks at {db_path}")
            return db_path
        else:
            print("No new documents to add.")
            return db_path

    def load_vectorstore(self, path: str) -> Optional[FAISS]:
        """
        Load a vector store from disk.
        
        Args:
            path: Path to the vector store
            
        Returns:
            Loaded FAISS vector store or None if not found
        """
        if not os.path.exists(path):
            print(f"Vector store not found at {path}")
            return None
        
        try:
            embeddings_model = self.get_embeddings_model()
            vector_store = FAISS.load_local(path, embeddings_model, allow_dangerous_deserialization=True)
            print(f"Vector store loaded from {path}")
            return vector_store
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return None
    
    def delete_vectorstore(self, path: str) -> bool:
        """
        Delete a vector store.
        
        Args:
            path: Path to the vector store
            
        Returns:
            True if deleted successfully, False otherwise
        """
        if not os.path.exists(path):
            print(f"Vector store not found at {path}")
            return False
        
        try:
            shutil.rmtree(path)
            print(f"Vector store deleted: {path}")
            return True
        except Exception as e:
            print(f"Error deleting vector store: {e}")
            return False
    
    def list_vectorstores(self, category: str = None) -> List[Dict[str, Any]]:
        """
        List available vector stores.
        
        Args:
            category: Optional category to filter by
            
        Returns:
            List of vector store information dictionaries
        """
        stores = []
        
        base_dir = self.settings["database_directory"]
        
        if category:
            categories = [category]
        else:
            # List all categories
            categories = [d for d in os.listdir(base_dir) 
                         if os.path.isdir(os.path.join(base_dir, d))]
        
        for cat in categories:
            cat_path = os.path.join(base_dir, cat)
            
            # Skip if not a directory
            if not os.path.isdir(cat_path):
                continue
                
            for db_name in os.listdir(cat_path):
                db_path = os.path.join(cat_path, db_name)
                
                # Skip if not a directory
                if not os.path.isdir(db_path):
                    continue
                
                # Get metadata
                metadata_path = os.path.join(db_path, "metadata.json")
                metadata = {}
                if os.path.exists(metadata_path):
                    try:
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                    except:
                        pass
                
                stores.append({
                    "name": db_name,
                    "category": cat,
                    "path": db_path,
                    "metadata": metadata,
                    "last_modified": datetime.datetime.fromtimestamp(
                        os.path.getmtime(db_path)
                    ).isoformat()
                })
        
        # Sort by last modified time, newest first
        stores.sort(key=lambda x: x["last_modified"], reverse=True)
        
        return stores
    
    def query_vectorstore(self, path: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query a vector store.
        
        Args:
            path: Path to the vector store
            query: Query string
            top_k: Number of results to return
            
        Returns:
            List of query results with text and metadata
        """
        vector_store = self.load_vectorstore(path)
        if not vector_store:
            return []
        
        try:
            # Perform the similarity search
            docs_with_scores = vector_store.similarity_search_with_score(query, k=top_k)
            
            results = []
            for doc, score in docs_with_scores:
                results.append({
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)  # Convert to float for JSON serialization
                })
            
            return results
        except Exception as e:
            print(f"Error querying vector store: {e}")
            return []
    
    def merge_vectorstores(self, paths: List[str], output_name: str, 
                          output_category: str = "merged") -> str:
        """
        Merge multiple vector stores into a new one.
        
        Args:
            paths: List of paths to vector stores to merge
            output_name: Name for the merged vector store
            output_category: Category for the merged vector store
            
        Returns:
            Path to the merged vector store
        """
        # Load all vector stores
        vector_stores = [self.load_vectorstore(path) for path in paths]
        vector_stores = [vs for vs in vector_stores if vs is not None]
        
        if not vector_stores:
            print("No valid vector stores to merge")
            return ""
        
        # Format database name with timestamp and model info
        db_name = self._format_db_name(output_name)
        
        # Create database path
        category_path = os.path.join(self.settings["database_directory"], output_category)
        os.makedirs(category_path, exist_ok=True)
        db_path = os.path.join(category_path, db_name)
        
        # Merge vector stores
        print(f"Merging {len(vector_stores)} vector stores...")
        
        # Start with the first vector store
        merged_vs = vector_stores[0]
        
        # Add documents from other vector stores
        for i, vs in enumerate(vector_stores[1:], 1):
            print(f"Merging vector store {i}/{len(vector_stores)-1}...")
            
            # Get all documents from the vector store
            retriever = vs.as_retriever(search_kwargs={"k": 1000000})  # Get all documents
            docs = retriever.get_relevant_documents("")  # Empty query to get all docs
            
            # Add documents to the merged vector store
            merged_vs.add_documents(docs)
        
        # Save the merged vector store
        os.makedirs(db_path, exist_ok=True)
        merged_vs.save_local(db_path)
        
        # Save metadata
        combined_files = []
        for path in paths:
            metadata_path = os.path.join(path, "metadata.json")
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        combined_files.extend(metadata.get("processed_files", []))
                except:
                    pass
        
        self._update_processed_files(db_path, combined_files)
        
        print(f"Vector stores merged at {db_path}")
        return db_path
    
    def clean_up_gpu_memory(self) -> None:
        """Clean up GPU memory by clearing PyTorch cache."""
        if cuda.is_available():
            cuda.empty_cache()
        gc.collect()

    def create_new_saved_vectorstore_streamlit(self, save_as: str, files: List[UploadedFileMimic],
                                               department: str) -> None:
        """Create a new vector store from uploaded files (Streamlit version)."""
        progress_placeholder = st.empty()

        existing_folder = self.check_existing_folder(department, save_as, self.settings["embeddings_model_path"])
        if save_as:
            save_as = self.prepare_save_as_name(save_as)
            department_to_save = st.session_state.logged_in['department']

            if files:
                self.handle_existing_folder(existing_folder, save_as, files, progress_placeholder)
            else:
                st.write("No documents uploaded!")
        else:
            st.write("No new chatbot name given!")

    def prepare_save_as_name(self, save_as: str) -> str:
        """Prepare save_as name by adding date and embeddings name."""
        save_as = self.add_date_to_string(save_as)
        save_as = self.add_embeddingsname_to_string(save_as, self.settings["embeddings_model_path"])
        return save_as

    def handle_existing_folder(self, existing_folder: str, save_as: str, files: List[UploadedFileMimic],
                               progress_placeholder) -> None:
        """Handle the case where the folder already exists and process the uploaded files."""
        results = []
        nr_file_processing = [0]

        if existing_folder:
            self.process_existing_folder(existing_folder, files, results, nr_file_processing, progress_placeholder)
        else:
            self.process_new_files(files)

    def process_existing_folder(self, existing_folder: str, files: List[UploadedFileMimic], results: List,
                                nr_file_processing: List, progress_placeholder) -> None:
        """Process the existing folder and update accordingly."""
        results = self.load_vector_db(existing_folder, self.settings["embeddings_model_path"])
        document_names_uploaded = self.get_unique_document_names_from_indexfile(f"{existing_folder}//index.pkl")
        files_to_remove = [file for file in files if file.name in document_names_uploaded]

        for file_to_remove in files_to_remove:
            files.remove(file_to_remove)

        organized_files = self.file_handler.organize_files(files)
        pdfs = self.file_handler.check_documents_streamlit(organized_files.get("pdf", []))

        if st.session_state.uploaded["submitted_illegal_check"]:
            self.update_folder_name(existing_folder, pdfs, nr_file_processing, progress_placeholder)

    def update_folder_name(self, existing_folder: str, pdfs: List, nr_file_processing: List,
                           progress_placeholder) -> None:
        """Update the folder name with the current date and file processing information."""
        pattern = r"\((\d+) of (\d+)\)"
        match = re.search(pattern, existing_folder)
        total_files = len(pdfs)
        new_date = datetime.datetime.now().strftime("%d-%m-%Y")

        if match:
            nr_file_processing[0] = int(match.group(1))
            total_files += nr_file_processing[0]

        new_nr_of_nr = f"({nr_file_processing[0]} of {total_files})"
        new_date_segment = f"___{new_date}___"
        updated_folder_name = re.sub(r"\(\d+ of \d+\)", new_nr_of_nr, existing_folder)
        updated_folder_name = re.sub(r"___\d{2}-\d{2}-\d{4}___", new_date_segment, updated_folder_name)

        if os.path.exists(existing_folder):
            os.rename(existing_folder, updated_folder_name)

    def process_new_files(self, files: List[UploadedFileMimic]) -> None:
        """Process new uploaded files."""
        organized_files = self.file_handler.organize_files(files)
        pdfs = self.file_handler.check_documents_streamlit(organized_files.get("pdf", []))
        total_files = len(pdfs)
        st.session_state.uploaded["organized_files"] = pdfs

        embeddings_model_instance = HuggingFaceEmbeddings(model_name=self.settings["embeddings_model_path"])
        self.process_files_in_executor(pdfs, embeddings_model_instance, total_files)

    def process_files_in_executor(self, pdfs: List, embeddings_model_instance, total_files: int) -> None:
        """Process files in a thread pool executor."""
        with ThreadPoolExecutor(max_workers=self.settings["max_workers"]) as executor:
            future_to_pdf = {}
            for pdf in pdfs:
                future = executor.submit(
                    self.create_vectorstore_from_docs,
                    [pdf],
                    embeddings_model_instance=embeddings_model_instance,
                    progress_placeholder=progress_placeholder,
                    department_to_save=department_to_save,
                    save_as=save_as,
                    nr_file_processing=nr_file_processing,
                    total_files=total_files,
                    previous_vectorstore=results
                )
                future_to_pdf[future] = pdf
                results = future.result()
                del future
                cuda.empty_cache()
                gc.collect()
        progress_placeholder.empty()
        st.success("All files processed successfully.")

    def create_new_saved_vectorstore(self, save_as: str, files: List[UploadedFileMimic], department: str) -> None:
        """Create a new vector store from uploaded files (Non-Streamlit version)."""
        existing_folder = self.check_existing_folder(department, save_as, self.settings["embeddings_model_path"])
        if save_as:
            save_as = self.add_date_to_string(save_as)
            save_as = self.add_embeddingsname_to_string(save_as, self.settings["embeddings_model_path"])
            department_to_save = department

            if files:
                results = []
                nr_file_processing = [0]
                if existing_folder:
                    results = self.load_vector_db(existing_folder, self.settings["embeddings_model_path"])
                    document_names_uploaded = self.get_unique_document_names_from_indexfile(
                        f"{existing_folder}//index.pkl")
                    files_to_remove = [file for file in files if file.name in document_names_uploaded]
                    for file_to_remove in files_to_remove:
                        files.remove(file_to_remove)
                    organized_files = self.file_handler.organize_files(files)
                    pdfs = self.file_handler.check_documents(organized_files.get("pdf", []))
                    if existing_folder:
                        pattern = r"\((\d+) of (\d+)\)"
                        match = re.search(pattern, existing_folder)
                        total_files = len(pdfs)
                        new_date = datetime.datetime.now().strftime("%d-%m-%Y")
                        if match:
                            nr_file_processing = [int(match.group(1))]
                            total_files += nr_file_processing[0]
                        new_nr_of_nr = f"({nr_file_processing[0]} of {total_files})"
                        new_date_segment = f"___{new_date}___"
                        updated_folder_name = re.sub(r"\(\d+ of \d+\)", new_nr_of_nr, existing_folder)
                        updated_folder_name = re.sub(r"___\d{2}-\d{2}-\d{4}___", new_date_segment, updated_folder_name)
                        if os.path.exists(existing_folder):
                            os.rename(existing_folder, updated_folder_name)
                else:
                    organized_files = self.file_handler.organize_files(uploaded_files=files)
                    pdfs = self.file_handler.check_documents(organized_files.get("pdf", []))
                    total_files = len(pdfs)

                embeddings_model_instance = HuggingFaceEmbeddings(model_name=self.settings["embeddings_model_path"])
                with ThreadPoolExecutor(max_workers=self.settings["max_workers"]) as executor:
                    future_to_pdf = {}
                    for pdf in pdfs:
                        future = executor.submit(
                            self.create_vectorstore_from_docs,
                            [pdf],
                            embeddings_model_instance=embeddings_model_instance,
                            department_to_save=department_to_save,
                            save_as=save_as,
                            nr_file_processing=nr_file_processing,
                            total_files=total_files,
                            previous_vectorstore=results
                        )
                        future_to_pdf[future] = pdf
                        results = future.result()
                        del future
                        cuda.empty_cache()
                        gc.collect()
                print("All files processed successfully.")
            else:
                print("No documents uploaded!")
        else:
            print("No new chatbot name given!")

    def check_existing_folder(self, department: str, input_name: str, input_embeddings: str) -> Optional[str]:
        """Check if a folder with the same name and embeddings exists."""
        formatted_embeddings = input_embeddings.replace("/", "SLASH")
        department_path = os.path.join(self.settings["database_directory"], department)
        if not os.path.exists(department_path):
            return None
        folder_pattern = re.compile(r"\(.*?\)(.*?)___(.*?)___(.*?)$")
        folders = [f for f in os.listdir(department_path) if os.path.isdir(os.path.join(department_path, f))]
        for folder in folders:
            match = folder_pattern.match(folder)
            if match:
                folder_name = match.group(1)
                embeddings = match.group(3)
                if folder_name == input_name and embeddings == formatted_embeddings:
                    return os.path.join(department_path, folder)
        return None

    def get_unique_document_names_from_indexfile(self, index_file_path: str) -> Set[str]:
        """Extract unique document names from the index file."""
        if not os.path.exists(index_file_path):
            return set()
        unique_documents = set()
        with open(index_file_path, 'rb') as f:
            index, metadata = pickle.load(f)
        if hasattr(index, "_dict"):
            docstore_dict = index._dict
            for doc_id, doc in docstore_dict.items():
                if isinstance(doc, Document):
                    name_match = re.search(r"Name of document: (.+)", doc.page_content)
                    location_match = re.search(r"Location of document: (.+)", doc.page_content)
                    if name_match:
                        document_name = name_match.group(1)
                        if location_match:
                            document_location = location_match.group(1)
                            document_name = f"{document_location}\\{document_name}"
                        unique_documents.add(document_name)
        return unique_documents

    def create_vectorstore_from_docs(self, pdf_docs: List[UploadedFileMimic],
                                     previous_vectorstore: Optional[FAISS] = None,
                                     embeddings_model_instance: Optional[HuggingFaceEmbeddings] = None,
                                     save_as: Optional[str] = None, department_to_save: Optional[str] = None,
                                     nr_file_processing: List[int] = [1], total_files: int = 1) -> Optional[FAISS]:
        """Create a vector store from PDF documents."""
        try:
            # Process documents
            processed_docs = []
            for pdf_doc in pdf_docs:
                # Process the PDF to get text, tables, and images
                text_content, last_updated = self.document_processor.process_pdf_text(pdf_doc)
                
                # Create chunks from the processed content
                chunks = self.document_processor.create_chunks_from_text(
                    text_content,
                    pdf_doc.name,
                    last_updated or datetime.datetime.now()
                )
                
                # Create documents for each chunk
                for chunk in chunks:
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "source": pdf_doc.name,
                            "last_updated": str(last_updated) if last_updated else str(datetime.datetime.now())
                        }
                    )
                    processed_docs.append(doc)

            # Create or update vector store
            if processed_docs:
                if previous_vectorstore:
                    # Add new documents to existing vector store
                    previous_vectorstore.add_documents(processed_docs)
                    vectorstore = previous_vectorstore
                else:
                    # Create new vector store
                    vectorstore = self.create_vectorstore_from_chunks(
                        [doc.page_content for doc in processed_docs],
                        embeddings_model_instance
                    )

                # Save the vector store if needed
                if save_as and department_to_save:
                    self.handle_results(
                        vectorstore,
                        previous_vectorstore,
                        pdf_docs,
                        nr_file_processing[0],
                        total_files,
                        department_to_save,
                        save_as
                    )

                return vectorstore

        except Exception as e:
            print(f"Error creating vector store: {e}")
            return None

    def create_vectorstore_from_pdf(self, pdf_files: List[UploadedFileMimic], document_processor: DocumentProcessor):
        """
        Create a vector store from PDFs by processing text, tables, and images.

        Args:
            pdf_files (List[UploadedFileMimic]): List of PDF files to process.
            document_processor (DocumentProcessor): Instance of DocumentProcessor to extract data.
        """
        all_text_chunks = []
        all_table_chunks = []
        all_image_metadata = []

        for pdf_file in pdf_files:
            print(f"Processing file: {pdf_file.name}")
            try:
                # Process the PDF to extract text, tables, and images
                processed_data = document_processor.process_pdf(pdf_file)

                # Extract text chunks
                text_chunks = document_processor.create_chunks_from_text(
                    processed_data["text"], pdf_file.name, processed_data["last_updated"]
                )
                all_text_chunks.extend(text_chunks)

                # Extract table chunks
                table_chunks = [document_processor.remove_patterns(table) for table in processed_data["tables"]]
                all_table_chunks.extend(table_chunks)

                # Extract image metadata
                all_image_metadata.extend(processed_data["images"])

            except Exception as e:
                print(f"Error processing file {pdf_file.name}: {e}")

        # Create embeddings for text and tables
        embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        text_vectorstore = self.create_vectorstore_from_chunks(all_text_chunks, embeddings_model)
        table_vectorstore = self.create_vectorstore_from_chunks(all_table_chunks, embeddings_model)

        # Combine text and table vector stores
        final_vectorstore = None
        if text_vectorstore and table_vectorstore:
            text_vectorstore.merge_from(table_vectorstore)
            final_vectorstore = text_vectorstore
        elif text_vectorstore:
            final_vectorstore = text_vectorstore
        elif table_vectorstore:
            final_vectorstore = table_vectorstore

        # Add image metadata to the vector store
        if final_vectorstore and all_image_metadata:
            for image_data in all_image_metadata:
                final_vectorstore.add_document({"content": image_data, "type": "image"})

        # Save the final vector store
        if final_vectorstore:
            self.save_vectorstore(final_vectorstore)
            print("Vector store created and saved successfully!")
        else:
            print("No vector store created. Check the input files and settings.")

    def create_vectorstore_from_chunks(self, text_chunks: List[str],
                                       embeddings_model_instance: HuggingFaceEmbeddings) -> Optional[FAISS]:
        """Create a vector store from text chunks."""
        try:
            # Create documents from chunks with metadata
            documents = [
                Document(
                    page_content=chunk,
                    metadata={"source": f"chunk_{i}", "type": "text"}
                ) for i, chunk in enumerate(text_chunks)
            ]
            
            # Create vector store with progress tracking
            with tqdm(total=len(documents), desc="Creating embeddings", unit="chunk") as pbar:
                # Create the vector store
                vectorstore = FAISS.from_documents(
                    documents,
                    embeddings_model_instance
                )
                pbar.update(len(documents))
            
            return vectorstore
        except Exception as e:
            print(f"Error creating vectorstore: {e}")
            return None

    def handle_results(self, vectorstore: FAISS, previous_vectorstore: Optional[FAISS],
                       pdf_docs: List[UploadedFileMimic], nr_file_processing: int, total_files: int,
                       department_to_save: str, save_as: str) -> None:
        """Handle the results of vector store creation."""
        try:
            if nr_file_processing == 1:
                old_save_path = os.path.join(self.settings["database_directory"], department_to_save,
                                             f"({nr_file_processing} of {total_files}){save_as}")
                os.makedirs(old_save_path, exist_ok=True)
            else:
                old_save_path = os.path.join(self.settings["database_directory"], department_to_save,
                                             f"({nr_file_processing - 1} of {total_files}){save_as}")
            vectorstore.save_local(old_save_path)
            new_save_path = os.path.join(self.settings["database_directory"], department_to_save,
                                         f"({nr_file_processing} of {total_files}){save_as}")
            if new_save_path != old_save_path:
                os.rename(old_save_path, new_save_path)
            backup_path = os.path.join(new_save_path, "index_backup")
            os.makedirs(backup_path, exist_ok=True)
            if previous_vectorstore and previous_vectorstore != []:
                previous_vectorstore.save_local(backup_path)
            pdf_save_dir = os.path.join(new_save_path, "pdfs")
            os.makedirs(pdf_save_dir, exist_ok=True)
            for pdf in pdf_docs:
                pdf_save_dir = os.path.join(new_save_path, "pdfs")
                os.makedirs(pdf_save_dir, exist_ok=True)
                pdf_path = os.path.join(pdf_save_dir, pdf.name)
                if not hasattr(pdf, 'last_updated'):
                    try:
                        with open(pdf_path, "wb") as f:
                            f.write(pdf.read())
                        print(f"Saved PDF: {pdf.name}")
                    except Exception as e:
                        print(f"Failed to save PDF {pdf.name}: {e}")
        except Exception as e:
            print(f"Error processing vectorstore: {e}")

    def load_vector_db(self, folder_path: str,
                       embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> FAISS:
        """Load a vector store from a folder."""
        embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
        if not os.path.exists(folder_path):
            raise ValueError(f"{folder_path} does not exist.")
        db = FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
        return db

    def add_date_to_string(self, string: str) -> str:
        """Add the current date to a string."""
        current_date = datetime.datetime.now().strftime("%d-%m-%Y")
        save_as_with_date = f"{string}___{current_date}"
        return save_as_with_date

    def add_embeddingsname_to_string(self, string: str, embeddingsname: str) -> str:
        """Add the embeddings model name to a string."""
        sanitized_embeddingsname = embeddingsname.replace("/", "SLASH")
        save_as_with_embeddingsname = f"{string}___{sanitized_embeddingsname}"
        return save_as_with_embeddingsname