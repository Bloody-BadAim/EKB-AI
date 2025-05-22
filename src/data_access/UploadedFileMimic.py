# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:12:46 2025

@author: JasperV
"""

import datetime
from io import BytesIO
from typing import Optional, Union

class UploadedFileMimic:
    """
    Represents a file uploaded by the user.
    
    This class mimics a file upload object to be used in processing pipelines.
    It can be created from file content bytes or from a BytesIO object.
    """
    def __init__(self, 
                name: str, 
                content: Union[bytes, BytesIO] = None,
                file_id: str = None, 
                last_updated: datetime.datetime = None, 
                type: str = None, 
                size: int = None):
        """
        Initialize an UploadedFileMimic instance.
        
        Args:
            name: Name of the file
            content: File content as bytes or BytesIO object
            file_id: Optional ID for the file
            last_updated: Last update timestamp
            type: MIME type of the file
            size: Size of the file in bytes
        """
        self.name = name
        self.file_id = file_id or f"file_{datetime.datetime.now().timestamp()}"
        self.last_updated = last_updated or datetime.datetime.now()
        
        if content is None:
            content = b""
            
        if isinstance(content, BytesIO):
            self._file = content
        else:
            self._file = BytesIO(content)
            
        self.size = size or len(self._file.getvalue())
        self.type = type or self._guess_type(name)

    def read(self) -> bytes:
        """Read the file content."""
        pos = self._file.tell()
        self._file.seek(0)
        content = self._file.read()
        self._file.seek(pos)  # Restore position
        return content

    def seek(self, pos: int) -> None:
        """Set the file pointer to a specific position."""
        self._file.seek(pos)
        
    def tell(self) -> int:
        """Return the current file position."""
        return self._file.tell()
        
    def _guess_type(self, filename: str) -> str:
        """
        Guess the MIME type based on file extension.
        
        Args:
            filename: Name of the file
            
        Returns:
            MIME type string
        """
        ext = filename.lower().split('.')[-1] if '.' in filename else ''
        
        mime_types = {
            'pdf': 'application/pdf',
            'doc': 'application/msword',
            'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'xls': 'application/vnd.ms-excel',
            'xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            'ppt': 'application/vnd.ms-powerpoint',
            'pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
            'txt': 'text/plain',
            'csv': 'text/csv',
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png',
        }
        
        return mime_types.get(ext, 'application/octet-stream')