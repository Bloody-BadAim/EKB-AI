#!/usr/bin/env python3
"""
Complete Streamlit RAG System with Multimodal Display Support
"""

import streamlit as st
import pandas as pd
import os
import json
import tempfile
import shutil
from pathlib import Path
import sys
from typing import List, Dict, Any
import io
import time
from datetime import datetime
import zipfile
from PIL import Image
import base64
from io import BytesIO

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.core.VectorStoreManager import VectorStoreManager
    from src.data_access.FileHandler import FileHandler
    from src.data_access.UploadedFileMimic import UploadedFileMimic
except ImportError as e:
    st.error(f"Import error: {e}")
    st.stop()


class CompleteStreamlitRAG:
    """Complete RAG system in Streamlit with multimodal support."""

    def __init__(self):
        st.set_page_config(
            page_title="Multimodal RAG System",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        self._initialize_session_state()
        self._load_custom_css()

    def _initialize_session_state(self):
        """Initialize Streamlit session state."""
        if 'vector_manager' not in st.session_state:
            st.session_state.vector_manager = None
        if 'current_vectorstore' not in st.session_state:
            st.session_state.current_vectorstore = None
        if 'vectorstores_list' not in st.session_state:
            st.session_state.vectorstores_list = []
        if 'query_results' not in st.session_state:
            st.session_state.query_results = []
        if 'processing_status' not in st.session_state:
            st.session_state.processing_status = None

    def _load_custom_css(self):
        """Load custom CSS for better UI."""
        st.markdown("""
        <style>
        .main-header {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            padding: 1rem;
            border-radius: 10px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
        }
        .multimodal-container {
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            padding: 1rem;
            margin: 1rem 0;
            background-color: #f8f9fa;
        }
        .table-container {
            max-height: 400px;
            overflow: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            padding: 0.5rem;
            background-color: white;
        }
        .image-container {
            text-align: center;
            padding: 1rem;
            background-color: white;
            border-radius: 5px;
            margin: 0.5rem 0;
        }
        </style>
        """, unsafe_allow_html=True)

    def run(self):
        """Main application runner."""
        # Header
        st.markdown("""
        <div class="main-header">
            <h1>🤖 Multimodal RAG System</h1>
            <p>Upload PDFs → Extract Text, Tables & Images → Query with Visual Results</p>
        </div>
        """, unsafe_allow_html=True)

        # Initialize system
        self._initialize_system()

        # Main workflow tabs
        tab1, tab2, tab3 = st.tabs(["📤 Upload & Process", "🔍 Query & Search", "📊 Manage Vectorstores"])

        with tab1:
            self._render_upload_tab()

        with tab2:
            self._render_query_tab()

        with tab3:
            self._render_manage_tab()

    def _initialize_system(self):
        """Initialize the RAG system."""
        if st.session_state.vector_manager is None:
            with st.spinner("🔄 Initializing multimodal RAG system..."):
                try:
                    settings = self._load_settings()
                    st.session_state.vector_manager = VectorStoreManager(settings)
                    st.success("✅ Multimodal RAG system initialized!")
                except Exception as e:
                    logger.exception("Exception during system initialization")
                    st.error(f"❌ Failed to initialize system: {e}")
                    st.stop()

    def _load_settings(self) -> Dict[str, Any]:
        """Load system settings optimized for multimodal Streamlit."""
        try:
            settings_path = PROJECT_ROOT / "settings.json"
            if settings_path.exists():
                with open(settings_path, 'r') as f:
                    settings = json.load(f)
            else:
                settings = {}
        except Exception as e:
            logger.exception("Exception in _load_settings")
            settings = {}

        # Multimodal-optimized defaults
        defaults = {
            "device": "cpu",
            "batch_size": 16,
            "enable_caching": True,
            "enable_deduplication": True,
            "auto_detect_language": True,
            "quality_threshold": 0.6,
            "max_workers": 2,
            "include_tables": True,
            "include_images": True,
            "extract_images": True,
            "extract_image_text": False,
        }

        return {**defaults, **settings}

    def _render_upload_tab(self):
        """Render the upload and processing tab."""
        st.header("📤 Upload PDFs and Create Multimodal Vectorstore")

        # Upload Files
        with st.container():
            st.markdown('<div class="multimodal-container">', unsafe_allow_html=True)
            st.subheader("📁 Step 1: Upload PDF Files")

            uploaded_files = st.file_uploader(
                "Choose PDF files",
                type=['pdf'],
                accept_multiple_files=True,
                help="Upload PDFs containing text, tables, and images"
            )

            if uploaded_files:
                st.write(f"📄 {len(uploaded_files)} files selected")

                # Preview what will be extracted
                with st.expander("📋 What will be extracted?"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.info("📝 **Text Content**\nAll textual content from PDFs")
                    with col2:
                        st.info("📊 **Tables**\nStructured tabular data")
                    with col3:
                        st.info("🖼️ **Images**\nDiagrams, charts, and figures")

            st.markdown('</div>', unsafe_allow_html=True)

        # Configure Vectorstore
        with st.container():
            st.markdown('<div class="multimodal-container">', unsafe_allow_html=True)
            st.subheader("⚙️ Step 2: Configure Vectorstore")

            col1, col2 = st.columns(2)

            with col1:
                vectorstore_name = st.text_input(
                    "Vectorstore Name",
                    value=f"multimodal_{datetime.now().strftime('%Y%m%d_%H%M')}",
                    help="Name for your multimodal vectorstore"
                )

            with col2:
                category = st.text_input(
                    "Category",
                    value="user_manuals",
                    help="Category for organization"
                )

            st.markdown('</div>', unsafe_allow_html=True)

        # Process Files
        with st.container():
            st.markdown('<div class="multimodal-container">', unsafe_allow_html=True)
            st.subheader("🔨 Step 3: Process and Create Multimodal Vectorstore")

            if uploaded_files and vectorstore_name:
                if st.button("🚀 Process Multimodal Content", type="primary"):
                    self._process_uploaded_files(uploaded_files, vectorstore_name, category)
            else:
                st.info("Please upload files and enter a vectorstore name first.")

            if st.session_state.processing_status:
                st.markdown(st.session_state.processing_status, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

    def _process_uploaded_files(self, uploaded_files, vectorstore_name: str, category: str):
        """Process uploaded files with multimodal extraction."""
        try:
            # Convert uploaded files
            pdf_files = []
            for uploaded_file in uploaded_files:
                file_content = uploaded_file.read()
                uploaded_file.seek(0)

                mimic_file = UploadedFileMimic(
                    name=uploaded_file.name,
                    content=file_content,
                    type=uploaded_file.type,
                    size=len(file_content)
                )
                pdf_files.append(mimic_file)

            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Validate files
            status_text.text("🔍 Validating PDF files...")
            progress_bar.progress(20)

            file_handler = FileHandler()
            legal_files = file_handler.check_documents(pdf_files)

            if not legal_files:
                st.error("❌ No valid PDF files to process")
                return

            # Create multimodal vectorstore
            status_text.text("🔨 Extracting text, tables, and images...")
            progress_bar.progress(40)

            start_time = time.time()

            db_path = st.session_state.vector_manager.create_vectorstore(
                name=vectorstore_name,
                pdf_files=legal_files,
                category=category
            )

            progress_bar.progress(80)

            if db_path:
                status_text.text("📊 Finalizing multimodal database...")
                progress_bar.progress(90)

                stats = st.session_state.vector_manager.get_statistics(db_path)
                processing_time = time.time() - start_time

                progress_bar.progress(100)
                status_text.text("✅ Multimodal processing complete!")

                # Success message with multimodal stats
                db_stats = stats.get("database", {})
                multimodal_stats = db_stats.get("multimodal_stats", {})

                st.session_state.processing_status = f'''
                <div class="success-box">
                    <h4>✅ Multimodal Vectorstore Created Successfully!</h4>
                    <ul>
                        <li><strong>Name:</strong> {vectorstore_name}</li>
                        <li><strong>Files processed:</strong> {len(legal_files)}</li>
                        <li><strong>Total chunks:</strong> {db_stats.get("total_chunks", 0)}</li>
                        <li><strong>📊 Tables extracted:</strong> {db_stats.get("total_tables", 0)}</li>
                        <li><strong>🖼️ Images extracted:</strong> {db_stats.get("total_images", 0)}</li>
                        <li><strong>Languages:</strong> {', '.join(db_stats.get("languages", ["N/A"]))}</li>
                        <li><strong>Processing time:</strong> {processing_time:.1f} seconds</li>
                    </ul>
                    <p><strong>Multimodal content distribution:</strong></p>
                    <ul>
                        <li>Chunks with tables: {multimodal_stats.get("chunks_with_tables", 0)}</li>
                        <li>Chunks with images: {multimodal_stats.get("chunks_with_images", 0)}</li>
                        <li>Chunks with both: {multimodal_stats.get("chunks_with_both", 0)}</li>
                    </ul>
                </div>
                '''

                st.session_state.current_vectorstore = db_path
                self._refresh_vectorstore_list()
                st.balloons()

            else:
                st.error("❌ Failed to create vectorstore")

        except Exception as e:
            logger.exception("Exception in _process_uploaded_files")
            st.error(f"❌ Error processing files: {e}")
            st.exception(e)

    def _render_query_tab(self):
        """Render the query tab with multimodal results."""
        st.header("🔍 Query Your Multimodal Documents")

        if not st.session_state.current_vectorstore:
            st.warning("⚠️ No vectorstore selected. Please create or select one.")
            self._render_vectorstore_selector()
            return

        # Current vectorstore info
        with st.expander("📊 Current Vectorstore Info", expanded=False):
            self._display_vectorstore_info()

        # Query interface
        st.subheader("💬 Ask Questions About Your Documents")

        # Query input
        col1, col2 = st.columns([4, 1])

        with col1:
            query = st.text_input(
                "Enter your question:",
                placeholder="e.g., 'Show me installation tables' or 'What warnings are shown in diagrams?'",
                help="Ask about text, tables, or images in your documents"
            )

        with col2:
            search_button = st.button("🔍 Search", type="primary")

        # Advanced options
        with st.expander("⚙️ Advanced Options", expanded=False):
            col1, col2, col3 = st.columns(3)

            with col1:
                top_k = st.slider("Number of results", 1, 10, 5)

            with col2:
                content_filter = st.multiselect(
                    "Content type filter",
                    ["Text only", "Has tables", "Has images"],
                    default=[]
                )

            with col3:
                show_debug = st.checkbox("Show debug info", value=False)

        # Perform search
        if search_button and query:
            self._perform_multimodal_search(query, top_k, content_filter, show_debug)

        # Display results
        if st.session_state.query_results:
            self._display_multimodal_results()

    def _perform_multimodal_search(self, query: str, top_k: int, content_filter: List[str], show_debug: bool):
        """Perform search with multimodal retrieval."""
        try:
            with st.spinner("🔍 Searching through multimodal content..."):
                # Perform search
                retrieved_docs = st.session_state.vector_manager.query_vectorstore(
                    path=st.session_state.current_vectorstore,
                    query=query,
                    top_k=top_k,
                    auto_translate=True
                )

                # Apply content filters
                if content_filter:
                    filtered_docs = []
                    for doc in retrieved_docs:
                        if "Text only" in content_filter and not (doc.get("has_tables") or doc.get("has_images")):
                            filtered_docs.append(doc)
                        elif "Has tables" in content_filter and doc.get("has_tables"):
                            filtered_docs.append(doc)
                        elif "Has images" in content_filter and doc.get("has_images"):
                            filtered_docs.append(doc)
                    retrieved_docs = filtered_docs

                st.session_state.query_results = retrieved_docs
                st.session_state.last_query = query
                st.session_state.show_debug = show_debug

                if retrieved_docs:
                    # Count multimodal content
                    total_tables = sum(len(doc.get("tables", [])) for doc in retrieved_docs)
                    total_images = sum(len(doc.get("images", [])) for doc in retrieved_docs)

                    st.success(
                        f"✅ Found {len(retrieved_docs)} results with {total_tables} tables and {total_images} images")
                else:
                    st.warning("⚠️ No results found. Try different keywords.")

        except Exception as e:
            logger.exception("Exception in _perform_multimodal_search")
            st.error(f"❌ Search failed: {e}")
            st.exception(e)

    def _display_multimodal_results(self):
        """Display search results with tables and images."""
        st.subheader("🔎 Multimodal Search Results")

        for i, result in enumerate(st.session_state.query_results):
            meta = result.get("metadata", {})
            source = meta.get("source", "unknown")
            section = meta.get("section", "")
            tables = result.get("tables", [])
            images = result.get("images", [])
            score = result.get("score", 0)
            relevance = result.get("relevance", 0)

            # Debug info
            if st.session_state.get("show_debug", False):
                with st.expander(f"🔍 Debug Info for Result {i + 1}"):
                    st.json({
                        "has_tables": result.get("has_tables"),
                        "has_images": result.get("has_images"),
                        "table_count": len(tables),
                        "image_count": len(images),
                        "metadata_keys": list(meta.keys())
                    })

            # Create result container
            with st.expander(
                    f"📄 Result {i + 1}: {source} | Score: {score:.3f} | "
                    f"📊 {len(tables)} tables | 🖼️ {len(images)} images",
                    expanded=(i == 0)
            ):
                # Metrics row
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("🎯 Relevance", f"{relevance:.3f}")
                with col2:
                    st.metric("📊 Tables", len(tables))
                with col3:
                    st.metric("🖼️ Images", len(images))
                with col4:
                    st.metric("🌍 Language", result.get("document_language", "unknown"))

                # Content tabs
                tabs = ["📝 Text"]
                if tables:
                    tabs.append(f"📊 Tables ({len(tables)})")
                if images:
                    tabs.append(f"🖼️ Images ({len(images)})")

                tab_objects = st.tabs(tabs)

                # Text content
                with tab_objects[0]:
                    text_content = result.get("text", "")
                    st.text_area(
                        "Text Content:",
                        value=text_content[:1000] + ("..." if len(text_content) > 1000 else ""),
                        height=200,
                        key=f"text_{i}",
                        disabled=True
                    )

                # Tables
                tab_idx = 1
                if tables:
                    with tab_objects[tab_idx]:
                        self._display_tables(tables, i)
                    tab_idx += 1

                # Images
                if images:
                    with tab_objects[tab_idx]:
                        self._display_images(images, i)

    def _display_tables(self, tables: List[Dict], result_idx: int):
        """Display tables in a structured format."""
        for j, table in enumerate(tables):
            st.subheader(f"Table {j + 1}")

            if isinstance(table, dict):
                if table.get("headers") and table.get("rows"):
                    try:
                        df = pd.DataFrame(table["rows"], columns=table["headers"])
                        # Display options
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.dataframe(df, use_container_width=True, height=300)

                        with col2:
                            # Download options
                            csv = df.to_csv(index=False)
                            st.download_button(
                                "📥 CSV",
                                data=csv,
                                file_name=f"table_r{result_idx}_t{j}.csv",
                                mime="text/csv",
                                key=f"csv_{result_idx}_{j}"
                            )

                            # Table info
                            st.caption(f"Format: {table.get('format', 'unknown')}")
                            st.caption(f"Size: {len(table['headers'])}×{len(table['rows'])}")

                    except Exception as e:
                        logger.exception("Exception in _display_tables")
                        st.error(f"Error displaying table: {e}")
                        st.code(table.get("raw_text", str(table)), language="text")
                else:
                    # Display raw text
                    st.code(table.get("raw_text", str(table)), language="text")
            else:
                st.code(str(table), language="text")

    def _display_images(self, images: List[Dict], result_idx: int):
        """Display images from base64 data."""
        cols = st.columns(min(len(images), 3))

        for j, image in enumerate(images):
            col_idx = j % 3

            with cols[col_idx]:
                if isinstance(image, dict) and "base64" in image:
                    try:
                        # Display base64 image
                        base64_data = image["base64"]
                        if base64_data.startswith("data:image"):
                            st.image(base64_data, caption=f"Image {j + 1}")
                        else:
                            # Add data URL prefix if missing
                            st.image(f"data:image/png;base64,{base64_data}", caption=f"Image {j + 1}")

                        # Image metadata
                        st.caption(f"Page: {image.get('page_number', 'unknown')}")

                        # Description if available
                        desc = image.get("description", "")
                        if desc and desc != "Extracted image":
                            st.info(f"Description: {desc}")

                        # Download button
                        if base64_data.startswith("data:image"):
                            img_data = base64.b64decode(base64_data.split(",")[1])
                        else:
                            img_data = base64.b64decode(base64_data)

                        st.download_button(
                            "📥 Download",
                            data=img_data,
                            file_name=f"img_r{result_idx}_i{j}.png",
                            mime="image/png",
                            key=f"img_{result_idx}_{j}"
                        )

                    except Exception as e:
                        logger.exception("Exception in _display_images")
                        st.error(f"Could not display image: {e}")
                        st.json(image)
                else:
                    st.warning("Image data not available")

    def _render_vectorstore_selector(self):
        """Render vectorstore selection with multimodal info."""
        st.subheader("📚 Select Multimodal Vectorstore")

        if st.button("🔄 Refresh List"):
            self._refresh_vectorstore_list()

        if st.session_state.vectorstores_list:
            for i, db_info in enumerate(st.session_state.vectorstores_list):
                with st.container():
                    col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

                    with col1:
                        st.write(f"**{db_info.get('name', 'Unknown')}**")
                        st.caption(f"Category: {db_info.get('category', 'Unknown')}")

                    with col2:
                        st.write(f"📄 {len(db_info.get('processed_files', []))} files")
                        st.write(f"🧩 {db_info.get('total_chunks', 0)} chunks")

                    with col3:
                        st.write(f"📊 {db_info.get('total_tables', 0)} tables")
                        st.write(f"🖼️ {db_info.get('total_images', 0)} images")

                    with col4:
                        if st.button("Load", key=f"load_{i}"):
                            st.session_state.current_vectorstore = db_info.get('path')
                            st.success(f"✅ Loaded: {db_info.get('name')}")
                            st.rerun()
        else:
            st.info("No multimodal vectorstores found. Create one in the 'Upload & Process' tab.")

    def _display_vectorstore_info(self):
        """Display information about the current vectorstore."""
        try:
            if st.session_state.vector_manager and st.session_state.current_vectorstore:
                stats = st.session_state.vector_manager.get_statistics(st.session_state.current_vectorstore)

                col1, col2, col3, col4, col5 = st.columns(5)

                with col1:
                    st.metric("📄 Files", len(stats.get('database', {}).get('processed_files', [])))

                with col2:
                    st.metric("🧩 Chunks", stats.get('database', {}).get('total_chunks', 0))

                with col3:
                    st.metric("📊 Tables", stats.get('database', {}).get('total_tables', 0))

                with col4:
                    st.metric("🖼️ Images", stats.get('database', {}).get('total_images', 0))

                with col5:
                    size_mb = stats.get('database_size_mb', 0)
                    st.metric("💾 Size", f"{size_mb:.1f} MB")

                # Multimodal stats
                multimodal_stats = stats.get('database', {}).get('multimodal_stats', {})
                if multimodal_stats:
                    st.caption(
                        f"Chunks with tables: {multimodal_stats.get('chunks_with_tables', 0)} | "
                        f"Chunks with images: {multimodal_stats.get('chunks_with_images', 0)} | "
                        f"Chunks with both: {multimodal_stats.get('chunks_with_both', 0)}"
                    )

        except Exception as e:
            logger.exception("Exception in _display_vectorstore_info")
            st.error(f"Error loading vectorstore info: {e}")

    def _refresh_vectorstore_list(self):
        """Refresh the list of available vectorstores."""
        try:
            if st.session_state.vector_manager:
                databases = st.session_state.vector_manager.list_databases()
                st.session_state.vectorstores_list = databases
        except Exception as e:
            logger.exception("Exception in _refresh_vectorstore_list")
            st.error(f"Error refreshing vectorstore list: {e}")

    def _render_manage_tab(self):
        """Render the vectorstore management tab with multimodal info."""
        st.header("📊 Manage Multimodal Vectorstores")

        # Refresh button
        if st.button("🔄 Refresh Vectorstore List"):
            self._refresh_vectorstore_list()

        # Display vectorstores
        if st.session_state.vectorstores_list:
            st.subheader(f"📚 Available Vectorstores ({len(st.session_state.vectorstores_list)})")

            for i, db_info in enumerate(st.session_state.vectorstores_list):
                with st.expander(f"📂 {db_info.get('name', 'Unknown')}", expanded=False):
                    # Basic info and multimodal stats
                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("**Basic Info:**")
                        st.write(f"• **Category:** {db_info.get('category', 'Unknown')}")
                        st.write(f"• **Files:** {len(db_info.get('processed_files', []))}")
                        st.write(f"• **Chunks:** {db_info.get('total_chunks', 0)}")
                        st.write(f"• **Languages:** {', '.join(db_info.get('languages', ['Unknown']))}")

                    with col2:
                        st.write("**Multimodal Content:**")
                        st.write(f"• **📊 Tables:** {db_info.get('total_tables', 0)}")
                        st.write(f"• **🖼️ Images:** {db_info.get('total_images', 0)}")
                        multimodal_stats = db_info.get('multimodal_stats', {})
                        if multimodal_stats:
                            st.write(f"• **With tables:** {multimodal_stats.get('chunks_with_tables', 0)} chunks")
                            st.write(f"• **With images:** {multimodal_stats.get('chunks_with_images', 0)} chunks")


                    # Action buttons
                    col1, col2, = st.columns(2)

                    with col1:
                        if st.button(f"🔍 Select", key=f"select_{i}"):
                            st.session_state.current_vectorstore = db_info.get('path')
                            st.success(f"✅ Selected: {db_info.get('name')}")
                            st.rerun()

                    with col2:
                        if st.button(f"📊 Detailed Stats", key=f"stats_{i}"):
                            self._show_detailed_stats(db_info.get('path'))

        else:
            st.info("No multimodal vectorstores found. Create one in the 'Upload & Process' tab.")

            # Quick start guide
            st.subheader("🚀 Quick Start Guide")
            st.markdown("""
            **Create your first multimodal vectorstore:**

            1. **Prepare PDFs** containing:
               - 📝 Text content (manuals, documentation)
               - 📊 Tables (specifications, data)
               - 🖼️ Images (diagrams, charts)

            2. Go to **📤 Upload & Process** tab

            3. Upload your PDFs and click **Process**

            4. The system will automatically:
               - Extract all text content
               - Parse and structure tables
               - Extract and encode images
               - Create searchable chunks

            5. Come back here to query your multimodal content!
            """)

    def _show_detailed_stats(self, db_path: str):
        """Show detailed statistics for a vectorstore."""
        try:
            stats = st.session_state.vector_manager.get_statistics(db_path)

            # Format stats for display
            formatted_stats = json.dumps(stats, indent=2, default=str)

            # Display in a modal-like expander
            with st.expander("📊 Detailed Statistics", expanded=True):
                st.code(formatted_stats, language="json")

                # Visualize multimodal distribution
                if "database" in stats and "multimodal_stats" in stats["database"]:
                    multimodal = stats["database"]["multimodal_stats"]

                    st.subheader("Multimodal Content Distribution")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Text Only",
                                  stats["database"]["total_chunks"] -
                                  multimodal.get("chunks_with_tables", 0) -
                                  multimodal.get("chunks_with_images", 0) +
                                  multimodal.get("chunks_with_both", 0))
                    with col2:
                        st.metric("With Tables", multimodal.get("chunks_with_tables", 0))
                    with col3:
                        st.metric("With Images", multimodal.get("chunks_with_images", 0))

        except Exception as e:
            logger.exception("Exception in _show_detailed_stats")
            st.error(f"Error loading detailed stats: {e}")


def main():
    """Main application entry point."""
    app = CompleteStreamlitRAG()
    app.run()


if __name__ == "__main__":
    main()