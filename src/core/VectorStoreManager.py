#!/usr/bin/env python3
"""
Streamlined VectorStoreManager focused on reliable multimodal content storage
"""

import os
import gc
import json
import re
import datetime
import hashlib
import pickle
import time
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Set
import logging
import numpy as np

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch import cuda
import torch

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.data_access.FileHandler import FileHandler
from src.utils.SettingsManager import load_component_settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages vector stores for RAG pipelines."""

    def __init__(self, settings=None):
        self.default_settings = {
            "embeddings_model_path": "sentence-transformers/all-MiniLM-L6-v2",
            "database_directory": "pdf--faiss-databases",
            "device": "cuda" if cuda.is_available() else "cpu",
            "batch_size": 32,
            "normalize_embeddings": True,
            "max_workers": 4,
        }

        if settings is not None:
            self.settings = {**self.default_settings, **settings}
        else:
            self.settings = self.default_settings
            
        self.document_processor = DocumentProcessor(settings)
        self.file_handler = FileHandler()
        
        os.makedirs(self.settings["database_directory"], exist_ok=True)

    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        """Initialize and return the embeddings model."""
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
        """Process PDF files and create a vector store."""
        print(f"Creating vector store: {name}")
        
        db_name = self._format_db_name(name)
        category_path = os.path.join(self.settings["database_directory"], category)
        os.makedirs(category_path, exist_ok=True)
        db_path = os.path.join(category_path, db_name)
        
        if os.path.exists(db_path):
            print(f"Database {db_path} already exists. Will update it with new files.")
            existing_files = self._get_processed_files(db_path)
            new_files = [f for f in pdf_files if f.name not in existing_files]
            
            if not new_files:
                print("All files are already in the database. No new files to process.")
                return db_path
            
            vector_store = self.load_vectorstore(db_path)
            return self._process_files_and_update_vectorstore(new_files, vector_store, db_path)
        else:
            return self._process_files_and_create_vectorstore(pdf_files, db_path)
    
    def _format_db_name(self, name: str) -> str:
        """Format the database name with timestamp and model info."""
        name = re.sub(r'[^\w\-\.]', '_', name)
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
        model_name = self.settings["embeddings_model_path"].split('/')[-1]
        return f"{name}_{date_str}_{model_name}"
    
    def _get_processed_files(self, db_path: str) -> Set[str]:
        """Get names of files that are already processed in the database."""
        metadata_path = os.path.join(db_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                return set(metadata.get("processed_files", []))
        return set()
    
    def _update_processed_files(self, db_path: str, file_names: List[str]) -> None:
        """Update the metadata of processed files."""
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
        """Process PDF files and create a new vector store."""
        processed_results = self.document_processor.process_multiple_pdfs(pdf_files)
        chunked_docs = self.document_processor.prepare_documents_for_embedding(processed_results)
        embeddings_model = self.get_embeddings_model()
        
        documents = [
            Document(page_content=chunk["text"], metadata=chunk["metadata"])
            for chunk in chunked_docs
        ]
        
        if documents:
            vector_store = FAISS.from_documents(documents, embeddings_model)
            os.makedirs(db_path, exist_ok=True)
            vector_store.save_local(db_path)
            self._update_processed_files(db_path, [pdf.name for pdf in pdf_files])
            print(f"Vector store created with {len(documents)} chunks at {db_path}")
            return db_path
        else:
            print("No documents to process.")
            return ""
    
    def _process_files_and_update_vectorstore(self, pdf_files: List[UploadedFileMimic], 
                                             vector_store: FAISS, db_path: str) -> str:
        """Process PDF files and update an existing vector store."""
        processed_results = self.document_processor.process_multiple_pdfs(pdf_files)
        chunked_docs = self.document_processor.prepare_documents_for_embedding(processed_results)
        
        documents = [
            Document(page_content=chunk["text"], metadata=chunk["metadata"])
            for chunk in chunked_docs
        ]
        
        if documents:
            vector_store.add_documents(documents)
            vector_store.save_local(db_path)
            self._update_processed_files(db_path, [pdf.name for pdf in pdf_files])
            print(f"Vector store updated with {len(documents)} new chunks at {db_path}")
            return db_path
        else:
            print("No new documents to add.")
            return db_path

    def load_vectorstore(self, path: str) -> Optional[FAISS]:
        """Load a vector store from disk."""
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
        """Delete a vector store."""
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
        """List available vector stores."""
        stores = []
        base_dir = self.settings["database_directory"]
        
        if category:
            categories = [category]
        else:
            categories = [d for d in os.listdir(base_dir) 
                         if os.path.isdir(os.path.join(base_dir, d))]
        
        for cat in categories:
            cat_path = os.path.join(base_dir, cat)
            
            if not os.path.isdir(cat_path):
                continue
                
            for db_name in os.listdir(cat_path):
                db_path = os.path.join(cat_path, db_name)
                
                if not os.path.isdir(db_path):
                    continue
                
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
        
        stores.sort(key=lambda x: x["last_modified"], reverse=True)
        return stores
    
    def query_vectorstore(self, path: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Query a vector store."""
        vector_store = self.load_vectorstore(path)
        if not vector_store:
            return []
        
        try:
            docs_with_scores = vector_store.similarity_search_with_score(query, k=top_k)
            
            results = []
            for doc, score in docs_with_scores:
                results.append({
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                })
            
            return results
        except Exception as e:
            print(f"Error querying vector store: {e}")
            return []
    
    def merge_vectorstores(self, paths: List[str], output_name: str, 
                          output_category: str = "merged") -> str:
        """Merge multiple vector stores into a new one."""
        vector_stores = [self.load_vectorstore(path) for path in paths]
        vector_stores = [vs for vs in vector_stores if vs is not None]
        
        if not vector_stores:
            print("No valid vector stores to merge")
            return ""
        
        db_name = self._format_db_name(output_name)
        category_path = os.path.join(self.settings["database_directory"], output_category)
        os.makedirs(category_path, exist_ok=True)
        db_path = os.path.join(category_path, db_name)
        
        print(f"Merging {len(vector_stores)} vector stores...")
        
        merged_vs = vector_stores[0]
        
        for i, vs in enumerate(vector_stores[1:], 1):
            print(f"Merging vector store {i}/{len(vector_stores)-1}...")
            retriever = vs.as_retriever(search_kwargs={"k": 1000000})
            docs = retriever.get_relevant_documents("")
            merged_vs.add_documents(docs)
        
        os.makedirs(db_path, exist_ok=True)
        merged_vs.save_local(db_path)
        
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

    def load_vector_db(self, folder_path: str,
                       embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> FAISS:
        """Load a vector store from a folder."""
        embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
        if not os.path.exists(folder_path):
            raise ValueError(f"{folder_path} does not exist.")
        db = FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
        return db