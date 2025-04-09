# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:12:46 2025

@author: JasperV
"""

import datetime
from io import BytesIO

class UploadedFileMimic:
    """Represents a file uploaded by the user."""
    def __init__(self, file_id: str, name: str, last_updated: datetime.datetime, type: str, size: int, data: bytes):
        self.file_id = file_id
        self.name = name
        self.last_updated = last_updated
        self.type = type
        self.size = size
        self._file = BytesIO(data)

    def read(self) -> bytes:
        """Read the file content."""
        return self._file.read()

    def seek(self, pos: int) -> None:
        """Set the file pointer to a specific position."""
        self._file.seek(pos)