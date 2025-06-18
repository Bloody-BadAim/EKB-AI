# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 11:12:46 2025

@author: JasperV
"""

import datetime
from io import BytesIO

class UploadedFileMimic:
    """Represents a file uploaded by the user."""
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def read(self):
        return self._content