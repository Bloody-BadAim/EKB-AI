# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:24:34 2025

@author: JasperV
"""

import os
import re
import gc
import datetime
import pickle
import torch
from PIL import Image as PILImage
from io import BytesIO
import base64
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
from torch import cuda
from tqdm import tqdm
from typing import List, Set, Optional
from transformers import CLIPProcessor, CLIPModel

from src.services.DocumentProcessor import DocumentProcessor
from src.data_access.UploadedFileMimic import UploadedFileMimic
from src.data_access.FileHandler import FileHandler
import logging

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Manages the creation, loading, and deletion of vector stores."""

    def __init__(self, settings=None):
        try:
            self.default_settings = {
                "embeddings model files": "D:\\Datascience\\Chatbot\\Models\\embeddings_models",
                "database directory path": "D:\\Datascience\\Chatbot\\Code\\pdf--faiss-databases",
                "embeddings name": "sentence-transformers/all-MiniLM-L6-v2",
                "nr of workers": 1,
            }
            if settings is not None:
                self.settings = {**self.default_settings, **settings}
            else:
                self.settings = self.default_settings
            self.document_processor = DocumentProcessor(settings)
            self.file_handler = FileHandler()
        except Exception as e:
            logger.exception("Exception in VectorStoreManager.__init__")

    def create_new_saved_vectorstore_streamlit(self, save_as: str, files: List[UploadedFileMimic], department: str) -> None:
        import streamlit as st
        try:
            progress_placeholder = st.empty()
            existing_folder = self.check_existing_folder(department, save_as, self.settings["embeddings name"])
            if save_as:
                save_as = self.prepare_save_as_name(save_as)
                department_to_save = st.session_state.logged_in['department']
                if files:
                    self.handle_existing_folder(existing_folder, save_as, files, progress_placeholder)
                else:
                    st.write("No documents uploaded!")
            else:
                st.write("No new chatbot name given!")
        except Exception as e:
            logger.exception("Exception in create_new_saved_vectorstore_streamlit")
            st.error(f"Error: {e}")

    def prepare_save_as_name(self, save_as: str) -> str:
        try:
            save_as = self.add_date_to_string(save_as)
            save_as = self.add_embeddingsname_to_string(save_as, self.settings["embeddings name"])
            return save_as
        except Exception as e:
            logger.exception("Exception in prepare_save_as_name")
            return save_as

    def handle_existing_folder(self, existing_folder: str, save_as: str, files: List[UploadedFileMimic], progress_placeholder) -> None:
        try:
            results = []
            nr_file_processing = [0]
            if existing_folder:
                self.process_existing_folder(existing_folder, files, results, nr_file_processing, progress_placeholder)
            else:
                self.process_new_files(files)
        except Exception as e:
            logger.exception("Exception in handle_existing_folder")

    def process_existing_folder(self, existing_folder: str, files: List[UploadedFileMimic], results: List, nr_file_processing: List, progress_placeholder) -> None:
        import streamlit as st
        try:
            results = self.load_vector_db(existing_folder, self.settings["embeddings name"])
            document_names_uploaded = self.get_unique_document_names_from_indexfile(f"{existing_folder}//index.pkl")
            files_to_remove = [file for file in files if file.name in document_names_uploaded]
            for file_to_remove in files_to_remove:
                files.remove(file_to_remove)
            organized_files = self.file_handler.organize_files(files)
            pdfs = self.file_handler.check_documents_streamlit(organized_files.get("pdf", []))
            if st.session_state.uploaded["submitted_illegal_check"]:
                self.update_folder_name(existing_folder, pdfs, nr_file_processing, progress_placeholder)
        except Exception as e:
            logger.exception("Exception in process_existing_folder")

    def update_folder_name(self, existing_folder: str, pdfs: List, nr_file_processing: List, progress_placeholder) -> None:
        try:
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
        except Exception as e:
            logger.exception("Exception in update_folder_name")

    def process_new_files(self, files: List[UploadedFileMimic]) -> None:
        import streamlit as st
        try:
            organized_files = self.file_handler.organize_files(files)
            pdfs = self.file_handler.check_documents_streamlit(organized_files.get("pdf", []))
            total_files = len(pdfs)
            st.session_state.uploaded["organized_files"] = pdfs
            embeddings_model_instance = HuggingFaceEmbeddings(model_name=self.settings["embeddings name"])
            self.process_files_in_executor(pdfs, embeddings_model_instance, total_files)
        except Exception as e:
            logger.exception("Exception in process_new_files")

    def process_files_in_executor(self, pdfs: List, embeddings_model_instance, total_files: int) -> None:
        try:
            with ThreadPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
                future_to_pdf = {}
                for pdf in pdfs:
                    future = executor.submit(
                        self.create_vectorstore_from_docs,
                        [pdf],
                        embeddings_model_instance=embeddings_model_instance,
                        progress_placeholder=None,
                        department_to_save=None,
                        save_as=None,
                        nr_file_processing=[0],
                        total_files=total_files,
                        previous_vectorstore=None
                    )
                    future_to_pdf[future] = pdf
                    results = future.result()
                    del future
                    cuda.empty_cache()
                    gc.collect()
            # progress_placeholder.empty()  # Only if using Streamlit
            # st.success("All files processed successfully.")
        except Exception as e:
            logger.exception("Exception in process_files_in_executor")

    def create_new_saved_vectorstore(self, save_as: str, files: List[UploadedFileMimic], department: str) -> None:
        try:
            existing_folder = self.check_existing_folder(department, save_as, self.settings["embeddings name"])
            if save_as:
                save_as = self.add_date_to_string(save_as)
                save_as = self.add_embeddingsname_to_string(save_as, self.settings["embeddings name"])
                department_to_save = department
                if files:
                    results = []
                    nr_file_processing = [0]
                    if existing_folder:
                        results = self.load_vector_db(existing_folder, self.settings["embeddings name"])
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
                    embeddings_model_instance = HuggingFaceEmbeddings(model_name=self.settings["embeddings name"])
                    with ThreadPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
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
        except Exception as e:
            logger.exception("Exception in create_new_saved_vectorstore")

    def check_existing_folder(self, department: str, input_name: str, input_embeddings: str) -> Optional[str]:
        try:
            formatted_embeddings = input_embeddings.replace("/", "SLASH")
            department_path = os.path.join(self.settings["database directory path"], department)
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
        except Exception as e:
            logger.exception("Exception in check_existing_folder")
            return None

    def get_unique_document_names_from_indexfile(self, index_file_path: str) -> Set[str]:
        try:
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
        except Exception as e:
            logger.exception("Exception in get_unique_document_names_from_indexfile")
            return set()

    def create_vectorstore_from_docs(self, pdf_docs: List[UploadedFileMimic],
                                     previous_vectorstore: Optional[FAISS] = None,
                                     embeddings_model_instance: Optional[HuggingFaceEmbeddings] = None,
                                     save_as: Optional[str] = None, department_to_save: Optional[str] = None,
                                     nr_file_processing: List[int] = [1], total_files: int = 1) -> Optional[FAISS]:
        try:
            if embeddings_model_instance is None:
                raise ValueError("Embeddings model instance must be provided.")

            all_text_chunks = []
            all_tables = []

            with ProcessPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
                future_to_pdf = {
                    executor.submit(
                        self.document_processor.process_pdf, pdf
                    ): pdf for pdf in pdf_docs
                }

                for future in tqdm(as_completed(future_to_pdf), total=len(pdf_docs), desc="Processing PDFs"):
                    pdf = future_to_pdf[future]
                    try:
                        result = future.result()
                        pdf_name = result["name"]
                        last_updated = result.get("last_updated")
                        text = result.get("text", "")
                        tables = result.get("tables", [])

                        if text:
                            text = self.document_processor.translate_nl_to_en(text)
                            text_chunks = self.document_processor.create_chunks_from_text(text, pdf_name, last_updated)
                            all_text_chunks.extend(text_chunks)
                        all_tables.extend(tables)
                    except Exception as exc:
                        logger.exception(f"PDF {getattr(pdf, 'name', 'unknown')} generated an exception: {exc}")

            del future_to_pdf
            cuda.empty_cache()

            text_vectorstores = []
            if all_text_chunks:
                with ThreadPoolExecutor(max_workers=self.settings["nr of workers"]) as executor:
                    chunk_batches = [all_text_chunks[i:i + 100] for i in range(0, len(all_text_chunks), 100)]
                    future_to_batch = {
                        executor.submit(self.create_vectorstore_from_chunks, batch, embeddings_model_instance): batch
                        for batch in chunk_batches
                    }
                    for future in tqdm(as_completed(future_to_batch), total=len(chunk_batches),
                                       desc="Creating Text Vectorstore"):
                        try:
                            vectorstore = future.result()
                            if vectorstore:
                                text_vectorstores.append(vectorstore)
                        except Exception as exc:
                            logger.exception(f"Error creating text vectorstore from batch: {exc}")

            table_vectorstore = None
            if all_tables:
                table_vectorstore = self.process_and_embed_tables(all_tables, embeddings_model_instance)

            final_vectorstore = None
            if text_vectorstores:
                final_vectorstore = text_vectorstores[0]
                for vs in text_vectorstores[1:]:
                    final_vectorstore.merge_from(vs)
            if table_vectorstore:
                if final_vectorstore:
                    final_vectorstore.merge_from(table_vectorstore)
                else:
                    final_vectorstore = table_vectorstore
            if isinstance(previous_vectorstore, FAISS) and final_vectorstore:
                final_vectorstore.merge_from(previous_vectorstore)
            elif isinstance(previous_vectorstore, FAISS):
                final_vectorstore = previous_vectorstore

            if final_vectorstore:
                nr_file_processing[0] += 1
                self.handle_results(
                    final_vectorstore,
                    previous_vectorstore,
                    pdf_docs,
                    nr_file_processing[0],
                    total_files,
                    department_to_save,
                    save_as
                )

            del text_vectorstores
            cuda.empty_cache()

            return final_vectorstore
        except Exception as e:
            logger.exception("Exception in create_vectorstore_from_docs")
            return None

    def create_vectorstore_from_chunks(self, chunks: List[Document], embeddings_model_instance) -> Optional[FAISS]:
        try:
            vectorstore = FAISS.from_documents(chunks, embedding=embeddings_model_instance)
            return vectorstore
        except Exception as e:
            logger.exception("Error creating vectorstore from chunks")
            return None

    def handle_results(self, vectorstore: FAISS, previous_vectorstore: Optional[FAISS],
                       pdf_docs: List[UploadedFileMimic], nr_file_processing: int, total_files: int,
                       department_to_save: str, save_as: str) -> None:
        try:
            if nr_file_processing == 1:
                old_save_path = os.path.join(self.settings["database directory path"], department_to_save,
                                             f"({nr_file_processing} of {total_files}){save_as}")
                os.makedirs(old_save_path, exist_ok=True)
            else:
                old_save_path = os.path.join(self.settings["database directory path"], department_to_save,
                                             f"({nr_file_processing - 1} of {total_files}){save_as}")
            vectorstore.save_local(old_save_path)
            new_save_path = os.path.join(self.settings["database directory path"], department_to_save,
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
                        logger.warning(f"Failed to save PDF {pdf.name}: {e}")
        except Exception as e:
            logger.exception("Error processing vectorstore in handle_results")

    def load_vector_db(self, folder_path: str, embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> FAISS:
        try:
            embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
            if not os.path.exists(folder_path):
                raise ValueError(f"{folder_path} does not exist.")
            db = FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
            return db
        except Exception as e:
            logger.exception("Exception in load_vector_db")
            raise

    def add_date_to_string(self, string: str) -> str:
        try:
            current_date = datetime.datetime.now().strftime("%d-%m-%Y")
            save_as_with_date = f"{string}___{current_date}"
            return save_as_with_date
        except Exception as e:
            logger.warning(f"Exception in add_date_to_string: {e}")
            return string

    def add_embeddingsname_to_string(self, string: str, embeddingsname: str) -> str:
        try:
            sanitized_embeddingsname = embeddingsname.replace("/", "SLASH")
            save_as_with_embeddingsname = f"{string}___{sanitized_embeddingsname}"
            return save_as_with_embeddingsname
        except Exception as e:
            logger.warning(f"Exception in add_embeddingsname_to_string: {e}")
            return string

    def process_and_embed_tables(self, tables: List[str], embeddings_model_instance):
        try:
            if not tables:
                logger.info("No tables found to embed")
                return None
            table_chunks = []
            for i, table in enumerate(tables):
                table_header = f"Table {i + 1}"
                table_chunk = f"{table_header}\n{table}"
                table_chunks.append(table_chunk)
            logger.info(f"Creating embeddings for {len(table_chunks)} tables...")
            table_vectorstore = FAISS.from_texts(
                texts=table_chunks,
                embedding=embeddings_model_instance
            )
            return table_vectorstore
        except Exception as e:
            logger.exception("Error creating table embeddings in process_and_embed_tables")
            return None

    def process_and_embed_images(self, image_docs: List["UploadedFileMimic"], embeddings_model_instance=None):
        try:
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            model.eval()
            if torch.cuda.is_available():
                model = model.to("cuda")
            image_documents = []
            embeddings = []
            metadatas = []
            docs = []
            for img_file in image_docs:
                try:
                    image = PILImage.open(BytesIO(img_file.read())).convert("RGB")
                    inputs = processor(images=image, return_tensors="pt")
                    if torch.cuda.is_available():
                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                    with torch.no_grad():
                        image_embedding = model.get_image_features(**inputs)
                        image_embedding = image_embedding / image_embedding.norm(p=2, dim=-1, keepdim=True)
                    page_number = getattr(img_file, "page_number", None)
                    file_name = getattr(img_file, "file_name", getattr(img_file, "name", None))
                    metadata = {
                        "source": img_file.name,
                        "file_name": file_name,
                    }
                    if page_number is not None:
                        metadata["page_number"] = page_number
                    doc = Document(
                        page_content=f"Image: {img_file.name}",
                        metadata=metadata
                    )
                    docs.append(doc)
                    embeddings.append(image_embedding.squeeze().cpu().numpy())
                    metadatas.append(doc.metadata)
                except Exception as e:
                    logger.warning(f"Failed to process image {getattr(img_file, 'name', 'unknown')}: {e}")
            if docs and embeddings:
                embedding_instance = CLIPEmbeddingsWrapper(model, processor)
                vectorstore = FAISS.from_documents(docs, embedding_instance)
                return vectorstore
        except Exception as e:
            logger.exception("Error embedding images in process_and_embed_images")
        return None

class CLIPEmbeddingsWrapper(Embeddings):
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            try:
                inputs = self.processor(text=text, return_tensors="pt", padding=True)
                with torch.no_grad():
                    output = self.model.get_text_features(**inputs)
                    output = output / output.norm(p=2, dim=-1, keepdim=True)
                    embeddings.append(output.squeeze().cpu().numpy())
            except Exception as e:
                logger.warning(f"Exception in embed_documents for text '{text}': {e}")
        return embeddings

    def embed_query(self, text):
        try:
            return self.embed_documents([text])[0]
        except Exception as e:
            logger.warning(f"Exception in embed_query for text '{text}': {e}")
            return