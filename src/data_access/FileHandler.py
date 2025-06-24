# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:14:20 2025

@author: JasperV
"""
import datetime
import os
import re
import logging

import json
import shutil
from filelock import FileLock
from pathlib import Path
from typing import List, Union, Dict, Optional

from src.data_access.UploadedFileMimic import UploadedFileMimic

# Constants
ILLEGAL_TERMS = {
    # General terms
    'cv', 'resume', 'vita', 'bio', 'profile',
    'id', 'passport', 'license', 'identification',
    'ssn', 'social', 'security', 'national', 'insurance',
    'bank', 'tax', 'statement', 'credit', 'debit', 'financial', 'salary', 'pay',
    'invoice', 'receipt', 'transaction', 'account',
    'medical', 'health', 'prescription', 'diagnosis', 'treatment',
    'patient', 'doctor', 'hospital',
    'court', 'legal', 'criminal', 'police', 'lawsuit', 'case',
    'attorney', 'lawyer', 'judge', 'testimony', 'witness',
    'birth', 'death', 'marriage', 'divorce', 'adoption',
    'wedding', 'certificate',
    'employee', 'employer', 'contract', 'termination', 'resignation',
    'performance', 'review', 'evaluation', 'hr', 'human', 'resources',
    'transcript', 'diploma', 'degree', 'school', 'university',
    'grade', 'academic', 'student',
    'visa', 'immigration', 'asylum', 'residency', 'citizenship',
    'background', 'check', 'clearance', 'confidential', 'private',
    'personal', 'sensitive', 'classified', 'secret',
    'biometric', 'fingerprint', 'retina', 'voiceprint', 'photo',
    'credit', 'loan', 'mortgage', 'asset', 'liability',
    'medication', 'insurance', 'healthcare', 'contact',
    'subpoena', 'settlement', 'plaintiff', 'defendant', 'privilege',
    'verification', 'description', 'reference', 'slip',
    'record', 'coursework', 'grades',
    'card', 'permit', 'work', 'student', 'green', 'residency',
    'code', 'password', 'authentication',
    'address', 'phone', 'email', 'number',
    'signature', 'agreement', 'consent', 'authorization',
    'identity', 'biometric', 'photo', 'passport', 'number',
    'account', 'credit', 'card', 'loan',
    'mortgage', 'asset', 'liability', 'salary', 'stub',
    'wage', 'employment', 'letter', 'notice',
    'report', 'sheet', 'certificate',
    'application', 'form', 'status', 'refugee',
    'investigation', 'screening', 'file', 'material',
    'document', 'data',

    # Dutch terms
    'cv', 'resumé', 'vita', 'bio', 'profiel',
    'id', 'paspoort', 'rijbewijs', 'identificatie',
    'bsn', 'socialezekerheidsnummer', 'verzekering', 'national',
    'bank', 'belasting', 'afschrift', 'krediet', 'debit', 'financieel', 'salaris', 'loon',
    'factuur', 'bon', 'transactie', 'rekening',
    'medisch', 'gezondheid', 'recept', 'diagnose', 'behandeling',
    'patiënt', 'arts', 'ziekenhuis',
    'rechtbank', 'juridisch', 'strafblad', 'politie', 'rechtszaak',
    'advocaat', 'rechter', 'getuigenis', 'getuige',
    'geboorte', 'overlijden', 'huwelijk', 'echtscheiding', 'adoptie',
    'begrafenis', 'huwelijksakte', 'diploma',
    'werknemer', 'werkgever', 'contract', 'ontslag', 'opzegging',
    'prestatie', 'beoordeling', 'evaluatie', 'personeelszaken',
    'cijferlijst', 'school', 'universiteit', 'graad', 'certificaat',
    'student', 'visum', 'immigratie', 'asiel', 'verblijfsvergunning', 'staatsburgerschap',
    'achtergrond', 'controle', 'vertrouwelijk', 'privé',
    'persoonlijk', 'gevoelig', 'geheim', 'classificatie', 'geheim',
    'biometrisch', 'vingerafdruk', 'retina', 'stemafdruk', 'foto',
    'krediet', 'lening', 'hypotheek', 'activum', 'verplichting',
    'medicatie', 'verzekering', 'gezondheidszorg', 'contact',
    'subpoena', 'schikking', 'eiser', 'gedaagde', 'privilege',
    'verificatie', 'omschrijving', 'referentie', 'bon',
    'record', 'cursuswerk', 'cijfers',
    'kaart', 'vergunning', 'werk', 'student', 'groen', 'verblijf',
    'code', 'wachtwoord', 'authenticatie',
    'adres', 'telefoon', 'email', 'nummer', 'handtekening',
    'overeenkomst', 'toestemming', 'autorisatie',
    'identiteit', 'biometrisch', 'foto', 'paspoort', 'nummer',
    'rekening', 'afschrift', 'krediet', 'kaart', 'lening',
    'hypotheek', 'activum', 'verplichting', 'salaris', 'loonstrook',
    'werk', 'brief', 'ontslag', 'opzegging',
    'prestatie', 'beoordeling', 'evaluatie', 'school', 'rapport',
    'cijfer', 'blad', 'diploma', 'graad', 'certificaat',
    'visum', 'aanvraag', 'formulier', 'verblijf', 'groene', 'kaart',
    'status', 'vluchteling', 'achtergrond', 'onderzoek', 'veiligheid',
    'screening', 'bestand', 'materiaal', 'document', 'gevoelig',
    'vertrouwelijk', 'geclassificeerd', 'privé', 'gegevens'
}

REGEX_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",  # US SSN
    r"\b\d{4}-\d{4}-\d{4}-\d{4}\b",  # Credit Card Number
    r"\b\d{10}\b",  # Generic phone number
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",  # Email address
    r"\b\d{9}\b",  # Dutch BSN (Burger Service Number)
]

logger = logging.getLogger(__name__)

class FileHandler:
    
    @staticmethod
    def read_data(file_path: str = "users.json") -> Dict:
        """Read data from a JSON file with locking."""
        lock_path = file_path + ".lock"
        lock = FileLock(lock_path)
        try:
            with lock:
                with open(file_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.exception(f"Exception in read_data for {file_path}")
            raise e

    @staticmethod
    def write_data(data: Dict, file_path: str = "users.json") -> None:
        """Write data to a JSON file with atomic writes."""
        temp_path = file_path + ".tmp"
        try:
            with open(temp_path, 'w') as temp_file:
                json.dump(data, temp_file)
            os.replace(temp_path, file_path)
        except Exception as e:
            logger.exception(f"Exception in write_data for {file_path}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise e
            
    @staticmethod
    def remove_embeddingsname_from_folder(folder: str) -> str:
        """Remove the embeddings name from a folder name."""
        try:
            parts = folder.split("___")
            if len(parts) == 3:
                folder_without_embeddingsname = f"{parts[0]}___{parts[1]}"
                return folder_without_embeddingsname
            else:
                return folder
        except Exception as e:
            logger.warning(f"Exception in remove_embeddingsname_from_folder: {e}")
            return folder

    @staticmethod
    def get_embeddingsname_from_folder(folder: str) -> Optional[str]:
        """Extract the embeddings name from a folder name."""
        try:
            parts = folder.split("___")
            if len(parts) == 3:
                embeddingsname = parts[2].replace("SLASH", "/")
                return embeddingsname
            else:
                return None
        except Exception as e:
            logger.warning(f"Exception in get_embeddingsname_from_folder: {e}")
            return None
        
    @staticmethod
    def add_date_to_string(string: str) -> str:
        """Add the current date to a string."""
        try:
            current_date = datetime.datetime.now().strftime("%d-%m-%Y")
            save_as_with_date = f"{string}___{current_date}"
            return save_as_with_date
        except Exception as e:
            logger.warning(f"Exception in add_date_to_string: {e}")
            return string

    @staticmethod
    def add_embeddingsname_to_string(string: str, embeddingsname: str) -> str:
        """Add the embeddings model name to a string."""
        try:
            sanitized_embeddingsname = embeddingsname.replace("/", "SLASH")
            save_as_with_embeddingsname = f"{string}___{sanitized_embeddingsname}"
            return save_as_with_embeddingsname
        except Exception as e:
            logger.warning(f"Exception in add_embeddingsname_to_string: {e}")
            return string

    @staticmethod
    def is_vectorstore_present(department: str, vectorstore: str, database_directory_path: str) -> bool:
        """Check if a vector store exists in the specified department."""
        try:
            department_path = os.path.join(database_directory_path, department)
            if not os.path.exists(department_path):
                return False
            folder_names = [f.name for f in os.scandir(department_path) if f.is_dir()]
            return vectorstore in folder_names
        except Exception as e:
            logger.warning(f"Exception in is_vectorstore_present: {e}")
            return False
        
    def organize_files(self, uploaded_files: List[UploadedFileMimic]) -> Dict[str, List[UploadedFileMimic]]:
        """Organize files by type (PDF, TXT, other)."""
        try:
            organized_files = {
                "pdf": [],
                "txt": [],
                "other": []
            }
            for uploaded_file in uploaded_files:
                if uploaded_file.name.endswith('.pdf'):
                    organized_files["pdf"].append(uploaded_file)
                elif uploaded_file.name.endswith('.txt'):
                    organized_files["txt"].append(uploaded_file)
                else:
                    organized_files["other"].append(uploaded_file)
            return organized_files
        except Exception as e:
            logger.warning(f"Exception in organize_files: {e}")
            return {"pdf": [], "txt": [], "other": []}
    
    def get_documents_from_directory(self, directory_path: str) -> List[UploadedFileMimic]:
        """Recursively collect PDF files from a directory and its subdirectories."""
        directory = Path(f"\\\\?\\{directory_path}")
        files = []
        files_processing = 0

        if not directory.is_dir() or not directory.exists():
            logger.error(f"Provided directory {directory_path} is not valid or accessible.")
            return files

        for file_path in directory.rglob("*.pdf"):
            try:
                if not file_path.exists():
                    logger.warning(f"File does not exist: {file_path}")
                    continue

                with open(file_path, "rb") as f:
                    files_processing += 1
                    file_content = f.read()
                    files.append(
                        UploadedFileMimic(
                            name=str(file_path.name),
                            content=file_content,
                            file_id=str(file_path),
                            last_updated=self.get_last_modification_time(file_path),
                            type="application/pdf",
                            size=os.path.getsize(file_path)
                        )
                    )
            except (FileNotFoundError, PermissionError) as error:
                logger.error(f"FileNotFoundError: {file_path} - {error}")
                continue
            except Exception as e:
                logger.error(f"Exception: {file_path} - {e}")
                continue

        return files

    def check_documents_streamlit(self, uploaded_files: List[UploadedFileMimic]) -> List[UploadedFileMimic]:
        """Check for illegal documents in the uploaded files (Streamlit version)."""
        import streamlit as st
        try:
            seen_files = set(file.name for file in st.session_state.uploaded["unique_files"])
            unique_files = st.session_state.uploaded["unique_files"].copy()
            for file in uploaded_files:
                if file.name not in seen_files:
                    seen_files.add(file.name)
                    unique_files.append(file)
        
            def illegal_check(file_name: str) -> bool:
                """Check if a file name contains illegal terms."""
                normalized_text = file_name.lower()
                words = re.findall(r'\b\w+\b', normalized_text)
                if ILLEGAL_TERMS.intersection(words):
                    return True
                for pattern in REGEX_PATTERNS:
                    if re.search(pattern, normalized_text):
                        return True
                return False
        
            potential_illegal_files = [file for file in unique_files if illegal_check(file.name)]
            current_file_names = set(file.name for file in unique_files)
            previous_file_names = set(file.name for file in st.session_state.uploaded['unique_files'])
            files_changed = current_file_names != previous_file_names
        
            if files_changed:
                new_files_status = {}
                for file in potential_illegal_files:
                    checkbox_key = f"checkbox_{file.name}"
                    if checkbox_key in st.session_state.uploaded['potential_illegal_files']:
                        new_files_status[checkbox_key] = st.session_state.uploaded['potential_illegal_files'][checkbox_key]
                    else:
                        new_files_status[checkbox_key] = False
                st.session_state.uploaded['potential_illegal_files'] = new_files_status
                st.session_state.uploaded['submitted_illegal_check'] = False
                st.session_state.uploaded['unique_files'] = unique_files
        
            if not st.session_state.uploaded['submitted_illegal_check']:
                if potential_illegal_files:
                    st.subheader(f"Check Potentially Illegal Documents for {st.session_state['save_as']}")
                    for file in potential_illegal_files:
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.write(file.name)
                        with col2:
                            checkbox_key = f"checkbox_{file.name}"
                            st.session_state.uploaded['potential_illegal_files'][checkbox_key] = st.checkbox(
                                "Is Legal", key=checkbox_key,
                                value=st.session_state.uploaded['potential_illegal_files'].get(checkbox_key, False)
                            )
                    if st.button("Submit"):
                        st.session_state.uploaded['submitted_illegal_check'] = True
                        st.rerun()
                else:
                    st.write("There are no potentially illegal documents to review.")
                    st.session_state.uploaded['submitted_illegal_check'] = True
        
            legal_files = []
            if st.session_state.uploaded['submitted_illegal_check']:
                st.subheader(f"Documents Check Complete for {st.session_state['save_as']}")
                st.success(f"Total of {len(st.session_state.uploaded['unique_files'])} checked. {len(st.session_state.uploaded['organized_files'])} are uploading")
                legal_files = [
                    file for file in unique_files
                    if f"checkbox_{file.name}" in st.session_state.uploaded['potential_illegal_files']
                    and st.session_state.uploaded['potential_illegal_files'][f"checkbox_{file.name}"]
                ]
                legal_files.extend(file for file in unique_files if file not in potential_illegal_files)
                illegal_files_from_state = [
                    file for file in unique_files
                    if f"checkbox_{file.name}" in st.session_state.uploaded['potential_illegal_files']
                    and not st.session_state.uploaded['potential_illegal_files'][f"checkbox_{file.name}"]
                ]
                if illegal_files_from_state:
                    st.write("The following files have been marked as illegal and are not used:")
                    for file in illegal_files_from_state:
                        st.write(file.name)
            return legal_files
        except Exception as e:
            logger.exception("Exception in check_documents_streamlit")
            return []

    def check_documents(self, uploaded_files: List[UploadedFileMimic]) -> List[UploadedFileMimic]:
        """Check for illegal documents in the uploaded files (Non-Streamlit version)."""
        try:
            unique_files = uploaded_files.copy()
        
            def illegal_check(file_name: str) -> bool:
                """Check if a file name contains illegal terms."""
                normalized_text = file_name.lower()
                words = re.findall(r'\b\w+\b', normalized_text)
                if ILLEGAL_TERMS.intersection(words):
                    return True
                for pattern in REGEX_PATTERNS:
                    if re.search(pattern, normalized_text):
                        return True
                return False
        
            potential_illegal_files = [file for file in unique_files if illegal_check(file.name)]
            legal_files = [file for file in unique_files if file not in potential_illegal_files]
            return legal_files
        except Exception as e:
            logger.exception("Exception in check_documents")
            return []

    def get_last_modification_time(self, file_path: str) -> Union[datetime.datetime, str]:
        """Get the last modification time of a file."""
        try:
            timestamp = os.path.getmtime(file_path)
            return datetime.datetime.fromtimestamp(timestamp)
        except FileNotFoundError:
            logger.warning(f"The file '{file_path}' does not exist.")
            return f"The file '{file_path}' does not exist."
        except Exception as e:
            logger.warning(f"Exception in get_last_modification_time: {e}")
            return f"Error: {e}"
    
    def delete_path(self, path: str, file: str, json_file: str = "") -> None:
        """Delete a file or folder at the specified path."""
        try:
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            if json_file:
                json_file_path = os.path.join(path, json_file)
                try:
                    with open(json_file_path, 'r') as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        if file in data:
                            data.remove(file)
                    with open(json_file_path, 'w') as f:
                        json.dump(data, f, indent=4)
                except Exception as e:
                    logger.warning(f"Error modifying JSON file: {e}")
        except Exception as e:
            logger.exception(f"Exception in delete_path for {file} in {path}: {e}")