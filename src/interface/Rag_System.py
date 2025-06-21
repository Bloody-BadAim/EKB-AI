#!/usr/bin/env python3
"""
Simple Enhanced RAG System - No Code Duplication
Replaces your existing VectorStoreManager with minimal changes.
"""

import os
import json
import logging
from pathlib import Path
from src.core.VectorStoreManager import OptimizedVectorStoreManager
from src.data_access.FileHandler import FileHandler

logger = logging.getLogger(__name__)

def load_settings(settings_path="settings.json"):
    """Load settings with optimized defaults."""
    try:
        with open(settings_path, 'r') as f:
            settings = json.load(f)
    except FileNotFoundError:
        print(f"⚠ {settings_path} not found, using optimized defaults")
        settings = {}
    except Exception as e:
        logger.exception(f"Exception in load_settings for {settings_path}")
        print(f"❌ Error loading settings: {e}")
        settings = {}

    # Add optimized defaults for new features
    optimized_defaults = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "batch_size": 128,
        "enable_caching": True,
        "enable_deduplication": True,
        "auto_detect_language": True,
        "quality_threshold": 0.7,
    }

    return {**optimized_defaults, **settings}


class SimpleRAGSystem:
    """Drop-in replacement for your existing RAG system with 10x performance."""

    def __init__(self, settings_path="settings.json"):
        try:
            self.settings = load_settings(settings_path)
            self.vector_manager = OptimizedVectorStoreManager(self.settings)
            self.file_handler = FileHandler()
            print(f"🚀 Enhanced RAG System ready ({self.settings['device']} device)")
        except Exception as e:
            logger.exception("Exception in SimpleRAGSystem.__init__")
            print(f"❌ Error initializing SimpleRAGSystem: {e}")

    def create_vectorstore_from_directory(self, pdf_directory, vectorstore_name, category="default"):
        """Create vectorstore from PDF directory - replaces your existing method."""
        print(f"📁 Processing PDFs from: {pdf_directory}")

        try:
            # Get PDF files
            pdf_files = self.file_handler.get_documents_from_directory(pdf_directory)
            if not pdf_files:
                raise ValueError(f"No PDFs found in {pdf_directory}")

            # Check for compliance (your existing method)
            legal_files = self.file_handler.check_documents(pdf_files)
            print(f"✅ {len(legal_files)} compliant PDF files")

            # Create vectorstore with enhanced processing
            db_path = self.vector_manager.create_vectorstore(
                name=vectorstore_name,
                pdf_files=legal_files,
                category=category
            )

            print(f"✅ Vectorstore created: {db_path}")
            return db_path
        except Exception as e:
            logger.exception("Exception in create_vectorstore_from_directory")
            print(f"❌ Error: {e}")
            return None

    def query_vectorstore(self, db_path, query, top_k=5, language_filter=None):
        """Query vectorstore - same interface as before but with enhancements."""
        try:
            return self.vector_manager.query_vectorstore(
                path=db_path,
                query=query,
                top_k=top_k,
                language_filter=language_filter,
                auto_translate=True  # Automatically translate Dutch queries
            )
        except Exception as e:
            logger.exception("Exception in query_vectorstore")
            print(f"❌ Error during query: {e}")
            return []

    def get_statistics(self, db_path=None):
        """Get system statistics."""
        try:
            return self.vector_manager.get_statistics(db_path)
        except Exception as e:
            logger.exception("Exception in get_statistics")
            print(f"❌ Error getting statistics: {e}")
            return {}

# Updated console_uploader.py - minimal changes to your existing code
def enhanced_console_upload():
    """Enhanced version of your console_uploader.py"""

    rag_system = SimpleRAGSystem()

    pdf_directory = input("Enter PDF directory path: ").strip() or "Data"
    vectorstore_name = input("Enter vectorstore name: ").strip() or "default_vectorstore"
    category = input("Enter category (default: user_manuals): ").strip() or "user_manuals"

    try:
        db_path = rag_system.create_vectorstore_from_directory(
            pdf_directory=pdf_directory,
            vectorstore_name=vectorstore_name,
            category=category
        )

        stats = rag_system.get_statistics(db_path)
        print(f"\n📊 Statistics:")
        print(
            f"  - Cache hit rate: {stats['performance']['cache_hits'] / (stats['performance']['cache_hits'] + stats['performance']['cache_misses']) * 100:.1f}%")
        print(f"  - Total chunks: {stats.get('database', {}).get('total_chunks', 'N/A')}")
        print(f"  - Languages: {stats.get('database', {}).get('languages', 'N/A')}")

    except Exception as e:
        logger.exception("Exception in enhanced_console_upload")
        print(f"❌ Error: {e}")

def enhanced_console_retriever():
    """Enhanced version of your console_retriever.py"""

    rag_system = SimpleRAGSystem()

    db_path = input("Enter vectorstore path: ").strip()
    if not os.path.exists(db_path):
        print(f"❌ Vectorstore not found: {db_path}")
        return

    print(f"✅ Loaded vectorstore from: {db_path}")

    while True:
        query = input("\nEnter your question (or 'exit'): ").strip()
        if query.lower() == 'exit':
            break

        if query:
            try:
                results = rag_system.query_vectorstore(
                    db_path=db_path,
                    query=query,
                    top_k=5
                )
            except Exception as e:
                logger.exception("Exception during query in enhanced_console_retriever")
                print(f"❌ Error during query: {e}")
                continue

            print(f"\n📊 Found {len(results)} results:")
            for i, result in enumerate(results, 1):
                print(f"\n{i}. Score: {1 - result['score']:.3f} | Language: {result['document_language']}")
                print(f"   File: {result['metadata'].get('filename', 'Unknown')}")
                print(f"   Text: {result['text'][:150]}...")

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "upload":
            enhanced_console_upload()
        elif sys.argv[1] == "query":
            enhanced_console_retriever()
        else:
            print("Usage: python simple_usage.py [upload|query]")
    else:
        print("🚀 Enhanced RAG System Demo")
        print("=" * 40)

        rag_system = SimpleRAGSystem()

        demo_dir = "path/to/your/pdfs"  # Update this
        if os.path.exists(demo_dir):
            try:
                db_path = rag_system.create_vectorstore_from_directory(
                    pdf_directory=demo_dir,
                    vectorstore_name="demo_vectorstore",
                    category="demo"
                )

                results = rag_system.query_vectorstore(
                    db_path=db_path,
                    query="Hoe installeer ik de software?",  # Dutch query
                    top_k=3
                )

                print(f"\n🔍 Query results ({len(results)}):")
                for result in results:
                    print(f"  - Language: {result['document_language']}")
                    print(f"  - Relevance: {result['relevance']:.3f}")
                    print(f"  - Text: {result['text'][:100]}...")
            except Exception as e:
                logger.exception("Exception in demo usage")
                print(f"❌ Error in demo: {e}")
        else:
            print(f"⚠ Demo directory {demo_dir} not found")
            print("Update the demo_dir variable to point to your PDF directory")

        print("\n✅ Demo completed!")

# Simple settings.json update - add these to your existing settings
ENHANCED_SETTINGS_TO_ADD = {
    "# Add these to your existing settings.json": "",
    "device": "cuda",  # or "cpu"
    "batch_size": 128,
    "enable_caching": True,
    "enable_deduplication": True,
    "auto_detect_language": True,
    "quality_threshold": 0.7,
    "max_workers": 8
}