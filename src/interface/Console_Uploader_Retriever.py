#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Console Uploader for PDF Processing System

This script provides a command-line interface for uploading and processing PDF files
using the DocumentProcessor and VectorStoreManager classes.

Usage:
    python console_uploader.py
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Optional

# Add the src directory to the path so we can import our modules
current_dir = Path(__file__).resolve().parent
src_dir = current_dir / 'src'
sys.path.insert(0, str(src_dir))

from src.services.DocumentProcessor import DocumentProcessor
from src.core.VectorStoreManager import VectorStoreManager
from src.data_access.UploadedFileMimic import UploadedFileMimic


class ConsoleUploader:
    """
    Console-based uploader for processing PDF files and creating vector stores.
    """

    def __init__(self, settings_path: str = "settings.json"):
        """
        Initialize the console uploader.

        Args:
            settings_path: Path to the settings JSON file
        """
        # Get the project root directory (where console_uploader.py is located)
        self.project_root = Path(__file__).resolve().parent.parent.parent

        # Set paths relative to project root
        self.settings_path = self.project_root / settings_path
        self.data_folder = self.project_root / "Data"  # Capital D to match your folder structure

        # Load settings with absolute path
        self.settings = self.load_settings(str(self.settings_path))

        # Force database directory to be relative to project root
        # Override the settings to ensure correct path
        db_dir_name = "pdf--faiss-databases"  # Default name
        if "database_directory" in self.settings:
            # Extract just the folder name, ignore any path
            db_path = Path(self.settings["database_directory"])
            db_dir_name = db_path.name  # Just get the folder name

        # Set absolute path relative to project root
        self.settings["database_directory"] = str(self.project_root / db_dir_name)

        self.document_processor = DocumentProcessor(self.settings)
        self.vector_store_manager = VectorStoreManager(self.settings)

        # Ensure data folder exists
        self.data_folder.mkdir(exist_ok=True)

    def load_settings(self, settings_path: str) -> dict:
        """
        Load settings from JSON file.

        Args:
            settings_path: Path to settings file

        Returns:
            Settings dictionary
        """
        try:
            with open(settings_path, 'r') as f:
                settings = json.load(f)

            # Convert settings to match expected format
            processed_settings = {
                "chunk_size": settings.get("chunk size", 1024),
                "chunk_overlap": int(settings.get("chunk size", 1024) * settings.get("chunk overlap %", 20) / 100),
                "nr_of_workers": settings.get("nr of workers", 1),
                "include_tables": settings.get("include tables", False),
                "include_images": True,  # Default to True
                "table_extraction_mode": "unstructured",
                "embeddings_model_path": settings.get("embeddings name", "sentence-transformers/all-MiniLM-L6-v2"),
                "database_directory": settings.get("database directory path", "pdf--faiss-databases"),
                "device": "cuda" if settings.get("n gpu layers", 0) > 0 else "cpu",
                "batch_size": 32,
                "normalize_embeddings": True,
                "max_workers": settings.get("nr of workers", 1),
            }

            print(f"✓ Settings loaded from {settings_path}")
            return processed_settings

        except FileNotFoundError:
            print(f"⚠ Settings file {settings_path} not found. Using default settings.")
            return {}
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing settings file: {e}")
            return {}

    def get_pdf_files_from_folder(self, folder_path: Path) -> List[Path]:
        """
        Get all PDF files from a folder.

        Args:
            folder_path: Path to the folder

        Returns:
            List of PDF file paths
        """
        if not folder_path.exists():
            print(f"❌ Folder {folder_path} does not exist.")
            return []

        pdf_files = list(folder_path.glob("*.pdf"))
        pdf_files.extend(folder_path.glob("*.PDF"))  # Case insensitive

        return sorted(pdf_files)

    def create_uploaded_file_mimic(self, file_path: Path) -> Optional[UploadedFileMimic]:
        """
        Create an UploadedFileMimic object from a file path.

        Args:
            file_path: Path to the file

        Returns:
            UploadedFileMimic object or None if file cannot be read
        """
        try:
            with open(file_path, 'rb') as f:
                content = f.read()

            return UploadedFileMimic(
                name=file_path.name,
                content=content,
                file_id=str(file_path),
                type="application/pdf",
                size=len(content)
            )
        except Exception as e:
            print(f"❌ Error reading file {file_path}: {e}")
            return None

    def display_menu(self) -> None:
        """Display the main menu."""
        print("\n" + "=" * 60)
        print("             PDF PROCESSING CONSOLE")
        print("=" * 60)
        print("1. Upload a single PDF file")
        print("2. Upload all PDF files from /data folder")
        print("3. List existing vector stores")
        print("4. Query a vector store")
        print("5. Delete a vector store")
        print("6. Settings")
        print("0. Exit")
        print("=" * 60)

    def upload_single_file(self) -> None:
        """Handle single file upload."""
        print("\n📁 Single File Upload")
        print("-" * 30)

        file_path = input("Enter the full path to the PDF file: ").strip()

        if not file_path:
            print("❌ No file path provided.")
            return

        file_path = Path(file_path)

        if not file_path.exists():
            print(f"❌ File {file_path} does not exist.")
            return

        if file_path.suffix.lower() != '.pdf':
            print("❌ File must be a PDF.")
            return

        # Create UploadedFileMimic object
        uploaded_file = self.create_uploaded_file_mimic(file_path)
        if not uploaded_file:
            return

        # Get vector store name
        vector_store_name = input("Enter name for the vector store: ").strip()
        if not vector_store_name:
            vector_store_name = file_path.stem

        # Get category
        category = input("Enter category (default: 'single_files'): ").strip()
        if not category:
            category = "single_files"

        # Process the file
        try:
            print(f"\n🔄 Processing {file_path.name}...")
            db_path = self.vector_store_manager.create_vectorstore(
                name=vector_store_name,
                pdf_files=[uploaded_file],
                category=category
            )

            if db_path:
                print(f"✅ Vector store created successfully at: {db_path}")
            else:
                print("❌ Failed to create vector store.")

        except Exception as e:
            print(f"❌ Error processing file: {e}")

    def upload_all_files_from_data_folder(self) -> None:
        """Handle batch upload from data folder."""
        print("\n📁 Batch Upload from /data folder")
        print("-" * 40)

        # Get PDF files from data folder
        pdf_files = self.get_pdf_files_from_folder(self.data_folder)

        if not pdf_files:
            print(f"❌ No PDF files found in {self.data_folder}")
            return

        print(f"📋 Found {len(pdf_files)} PDF files:")
        for i, pdf_file in enumerate(pdf_files, 1):
            file_size = pdf_file.stat().st_size / (1024 * 1024)  # Size in MB
            print(f"   {i}. {pdf_file.name} ({file_size:.1f} MB)")

        # Confirm processing
        confirm = input(f"\nProcess all {len(pdf_files)} files? (y/n): ").strip().lower()
        if confirm != 'y':
            print("❌ Operation cancelled.")
            return

        # Get vector store name
        vector_store_name = input("Enter name for the vector store: ").strip()
        if not vector_store_name:
            vector_store_name = f"batch_upload_{len(pdf_files)}_files"

        # Get category
        category = input("Enter category (default: 'batch_uploads'): ").strip()
        if not category:
            category = "batch_uploads"

        # Create UploadedFileMimic objects
        uploaded_files = []
        for pdf_file in pdf_files:
            uploaded_file = self.create_uploaded_file_mimic(pdf_file)
            if uploaded_file:
                uploaded_files.append(uploaded_file)

        if not uploaded_files:
            print("❌ No files could be loaded.")
            return

        # Process the files
        try:
            print(f"\n🔄 Processing {len(uploaded_files)} files...")
            db_path = self.vector_store_manager.create_vectorstore(
                name=vector_store_name,
                pdf_files=uploaded_files,
                category=category
            )

            if db_path:
                print(f"✅ Vector store created successfully at: {db_path}")
                print(f"📊 Processed {len(uploaded_files)} files")
            else:
                print("❌ Failed to create vector store.")

        except Exception as e:
            print(f"❌ Error processing files: {e}")

    def list_vector_stores(self) -> None:
        """List existing vector stores."""
        print("\n📋 Existing Vector Stores")
        print("-" * 30)

        stores = self.vector_store_manager.list_vectorstores()

        if not stores:
            print("No vector stores found.")
            return

        print(f"Found {len(stores)} vector stores:\n")

        for i, store in enumerate(stores, 1):
            print(f"{i}. {store['name']}")
            print(f"   Category: {store['category']}")
            print(f"   Path: {store['path']}")
            print(f"   Last Modified: {store['last_modified']}")

            # Show processed files if available
            metadata = store.get('metadata', {})
            processed_files = metadata.get('processed_files', [])
            if processed_files:
                print(f"   Files ({len(processed_files)}): {', '.join(processed_files[:3])}")
                if len(processed_files) > 3:
                    print(f"                    ... and {len(processed_files) - 3} more")
            print()

    def query_vector_store(self) -> None:
        """Query a vector store."""
        print("\n🔍 Query Vector Store")
        print("-" * 25)

        stores = self.vector_store_manager.list_vectorstores()

        if not stores:
            print("No vector stores found.")
            return

        # Display available stores
        print("Available vector stores:")
        for i, store in enumerate(stores, 1):
            print(f"{i}. {store['name']} ({store['category']})")

        # Get user selection
        try:
            selection = int(input(f"\nSelect a vector store (1-{len(stores)}): "))
            if selection < 1 or selection > len(stores):
                print("❌ Invalid selection.")
                return

            selected_store = stores[selection - 1]

        except ValueError:
            print("❌ Invalid input. Please enter a number.")
            return

        # Get query
        query = input("Enter your query: ").strip()
        if not query:
            print("❌ No query provided.")
            return

        # Get number of results
        try:
            top_k = int(input("Number of results to return (default: 5): ") or "5")
        except ValueError:
            top_k = 5

        # Perform query
        try:
            print(f"\n🔍 Searching in {selected_store['name']}...")
            results = self.vector_store_manager.query_vectorstore(
                path=selected_store['path'],
                query=query,
                top_k=top_k
            )

            if not results:
                print("No results found.")
                return

            print(f"\n📊 Found {len(results)} results:\n")

            for i, result in enumerate(results, 1):
                print(f"Result {i} (Score: {result['score']:.4f})")
                print(f"Source: {result['metadata'].get('filename', 'Unknown')}")
                print(f"Text: {result['text']}...")
                print("-" * 50)

        except Exception as e:
            print(f"❌ Error querying vector store: {e}")

    def delete_vector_store(self) -> None:
        """Delete a vector store."""
        print("\n🗑️ Delete Vector Store")
        print("-" * 25)

        stores = self.vector_store_manager.list_vectorstores()

        if not stores:
            print("No vector stores found.")
            return

        # Display available stores
        print("Available vector stores:")
        for i, store in enumerate(stores, 1):
            print(f"{i}. {store['name']} ({store['category']})")

        # Get user selection
        try:
            selection = int(input(f"\nSelect a vector store to delete (1-{len(stores)}): "))
            if selection < 1 or selection > len(stores):
                print("❌ Invalid selection.")
                return

            selected_store = stores[selection - 1]

        except ValueError:
            print("❌ Invalid input. Please enter a number.")
            return

        # Confirm deletion
        confirm = input(f"Are you sure you want to delete '{selected_store['name']}'? (y/n): ").strip().lower()
        if confirm != 'y':
            print("❌ Operation cancelled.")
            return

        # Delete the vector store
        try:
            success = self.vector_store_manager.delete_vectorstore(selected_store['path'])
            if success:
                print(f"✅ Vector store '{selected_store['name']}' deleted successfully.")
            else:
                print("❌ Failed to delete vector store.")
        except Exception as e:
            print(f"❌ Error deleting vector store: {e}")

    def show_settings(self) -> None:
        """Display current settings."""
        print("\n⚙️ Current Settings")
        print("-" * 20)

        for key, value in self.settings.items():
            print(f"{key}: {value}")

        print(f"\nProject root: {self.project_root.absolute()}")
        print(f"Data folder: {self.data_folder.absolute()}")
        print(f"Data folder exists: {self.data_folder.exists()}")
        print(f"Database directory: {self.settings.get('database_directory', 'Not set')}")

    def run(self) -> None:
        """Run the console uploader."""
        print("🚀 PDF Processing Console Started")
        print(f"📁 Data folder: {self.data_folder.absolute()}")

        while True:
            self.display_menu()

            try:
                choice = input("\nEnter your choice: ").strip()

                if choice == '0':
                    print("👋 Goodbye!")
                    break
                elif choice == '1':
                    self.upload_single_file()
                elif choice == '2':
                    self.upload_all_files_from_data_folder()
                elif choice == '3':
                    self.list_vector_stores()
                elif choice == '4':
                    self.query_vector_store()
                elif choice == '5':
                    self.delete_vector_store()
                elif choice == '6':
                    self.show_settings()
                else:
                    print("❌ Invalid choice. Please try again.")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")

            # Wait for user to continue
            input("\nPress Enter to continue...")


def main():
    """Main function to run the console uploader."""
    parser = argparse.ArgumentParser(description="Console uploader for PDF processing")
    parser.add_argument(
        "--settings",
        default="settings.json",
        help="Path to settings JSON file (default: settings.json)"
    )

    args = parser.parse_args()

    # Initialize and run the uploader
    uploader = ConsoleUploader(args.settings)
    uploader.run()


if __name__ == "__main__":
    main()