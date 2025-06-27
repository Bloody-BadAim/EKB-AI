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


class StreamlitRAG:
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
        except:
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
        """Display tables in a structured format with proper error handling."""
        for j, table in enumerate(tables):
            st.subheader(f"Table {j + 1}")

            if isinstance(table, dict):
                headers = table.get("headers", [])
                rows = table.get("rows", [])

                # FIXED: Better validation and handling
                if headers and rows:
                    try:
                        # Clean and validate headers
                        clean_headers = []
                        for header in headers:
                            if header and str(header).strip():
                                clean_headers.append(str(header).strip())
                            else:
                                clean_headers.append(f"Column_{len(clean_headers) + 1}")

                        # Ensure we have at least one header
                        if not clean_headers:
                            clean_headers = [f"Column_{i + 1}" for i in range(len(rows[0]) if rows else 1)]

                        # Clean and validate rows
                        clean_rows = []
                        expected_cols = len(clean_headers)

                        for row_idx, row in enumerate(rows):
                            if isinstance(row, (list, tuple)):
                                clean_row = []
                                for cell in row:
                                    # Convert cell to string and clean
                                    cell_str = str(cell).strip() if cell is not None else ""
                                    clean_row.append(cell_str)

                                # FIXED: Adjust row length to match headers
                                if len(clean_row) > expected_cols:
                                    # Truncate extra columns
                                    clean_row = clean_row[:expected_cols]
                                    st.warning(
                                        f"⚠️ Row {row_idx + 1} had {len(row)} columns, truncated to {expected_cols}")
                                elif len(clean_row) < expected_cols:
                                    # Pad with empty strings
                                    clean_row.extend([""] * (expected_cols - len(clean_row)))
                                    st.info(f"ℹ️ Row {row_idx + 1} had {len(row)} columns, padded to {expected_cols}")

                                clean_rows.append(clean_row)
                            else:
                                # Handle single value rows
                                single_value = str(row).strip() if row is not None else ""
                                padded_row = [single_value] + [""] * (expected_cols - 1)
                                clean_rows.append(padded_row)

                        # Create DataFrame with proper error handling
                        if clean_rows:
                            try:
                                df = pd.DataFrame(clean_rows, columns=clean_headers)

                                # Display options
                                col1, col2 = st.columns([3, 1])

                                with col1:
                                    st.dataframe(df, use_container_width=True, height=300)

                                with col2:
                                    # Table info
                                    st.caption(f"📊 **Table Info:**")
                                    st.caption(f"Size: {len(clean_headers)}×{len(clean_rows)}")
                                    st.caption(f"Format: {table.get('format', 'unknown')}")

                                    # Download options
                                    csv = df.to_csv(index=False)
                                    st.download_button(
                                        "📥 Download CSV",
                                        data=csv,
                                        file_name=f"table_r{result_idx}_t{j}.csv",
                                        mime="text/csv",
                                        key=f"csv_{result_idx}_{j}"
                                    )

                            except Exception as df_error:
                                st.error(f"❌ Error creating DataFrame: {df_error}")
                                # Fallback to simple display
                                self._display_table_fallback(table, j, result_idx)

                        else:
                            st.warning("⚠️ Table has no valid data rows")
                            self._display_table_fallback(table, j, result_idx)

                    except Exception as e:
                        st.error(f"❌ Error processing table structure: {e}")
                        # Show debug info
                        with st.expander("🔧 Debug Info", expanded=False):
                            st.write("**Headers:**", headers)
                            st.write("**First few rows:**", rows[:3] if rows else "No rows")
                            st.write("**Headers length:**", len(headers))
                            st.write("**Row lengths:**",
                                     [len(row) if isinstance(row, (list, tuple)) else 1 for row in rows[:5]])

                        # Fallback display
                        self._display_table_fallback(table, j, result_idx)

                else:
                    # No structured data - display raw text
                    self._display_table_fallback(table, j, result_idx)

            else:
                # Table is not a dict
                st.code(str(table), language="text")

    def _display_table_fallback(self, table: Dict, table_idx: int, result_idx: int):
        """Fallback method to display table when structured display fails."""
        st.write("**Raw Table Data:**")

        # Try to display raw text if available
        raw_text = table.get("raw_text", "")
        if raw_text:
            st.code(raw_text, language="text")
        else:
            # Display the table dict structure
            st.json(table)

        # Still provide download option
        if raw_text:
            st.download_button(
                "📥 Download Raw Text",
                data=raw_text,
                file_name=f"table_raw_r{result_idx}_t{table_idx}.txt",
                mime="text/plain",
                key=f"raw_{result_idx}_{table_idx}"
            )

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
            st.error(f"Error loading vectorstore info: {e}")

    def _refresh_vectorstore_list(self):
        """Refresh the list of available vectorstores."""
        try:
            if st.session_state.vector_manager:
                databases = st.session_state.vector_manager.list_databases()
                st.session_state.vectorstores_list = databases
        except Exception as e:
            st.error(f"Error refreshing vectorstore list: {e}")

    def _render_manage_tab(self):
        """Render the vectorstore management tab with multimodal info and cache management."""
        st.header("📊 Manage Multimodal Vectorstores")

        # ============================================================================
        # MODEL CACHE MANAGEMENT SECTION
        # ============================================================================
        st.subheader("🔧 Model Cache Management")

        with st.container():
            st.markdown('<div class="multimodal-container">', unsafe_allow_html=True)

            if st.session_state.vector_manager:
                try:
                    cache_info = st.session_state.vector_manager.get_cache_info()
                    cache_sizes = cache_info["sizes_mb"]

                    # Cache Status Overview
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric(
                            "Cache Status",
                            "Enabled" if cache_info['enabled'] else "Disabled",
                            delta="Active" if cache_info['enabled'] else "Inactive"
                        )

                    with col2:
                        st.metric(
                            "Total Cache Size",
                            f"{cache_sizes['total']:.1f} MB",
                            delta=f"{cache_sizes['total']:.0f} MB saved"
                        )

                    with col3:
                        st.metric(
                            "Embeddings Cache",
                            f"{cache_sizes['embeddings']:.1f} MB",
                            delta="Ready" if cache_sizes['embeddings'] > 0 else "Empty"
                        )

                    with col4:
                        st.metric(
                            "ML Models Cache",
                            f"{cache_sizes['table_models']:.1f} MB",
                            delta="Ready" if cache_sizes['table_models'] > 0 else "Empty"
                        )

                    # Detailed Cache Information
                    with st.expander("📋 Detailed Cache Information", expanded=False):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**Cache Directories:**")
                            st.code(f"""
    Cache Root: {cache_info['cache_root']}
    ├── embeddings/     {cache_sizes['embeddings']:.1f} MB
    ├── unstructured/   {cache_sizes['unstructured']:.1f} MB  
    ├── table_models/   {cache_sizes['table_models']:.1f} MB
    ├── torch/          {cache_sizes['torch']:.1f} MB
    └── huggingface/    {cache_sizes['huggingface']:.1f} MB
                            """, language="text")

                        with col2:
                            st.write("**Cache Statistics:**")
                            st.json({
                                "enabled": cache_info['enabled'],
                                "total_size_mb": round(cache_sizes['total'], 2),
                                "component_sizes": {
                                    "embeddings": round(cache_sizes['embeddings'], 2),
                                    "unstructured": round(cache_sizes['unstructured'], 2),
                                    "table_models": round(cache_sizes['table_models'], 2),
                                    "torch": round(cache_sizes['torch'], 2),
                                    "huggingface": round(cache_sizes['huggingface'], 2)
                                }
                            })

                    # Cache Management Actions
                    st.write("**Cache Actions:**")
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        if st.button("🔄 Preload All Models", type="primary"):
                            with st.spinner("⏳ Preloading models to cache..."):
                                try:
                                    st.session_state.vector_manager.preload_models()
                                    st.success("✅ All models preloaded successfully!")
                                    st.balloons()
                                    time.sleep(1)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"❌ Failed to preload models: {e}")

                    with col2:
                        if st.button("📊 Refresh Cache Info"):
                            st.success("✅ Cache information refreshed!")
                            st.rerun()

                    with col3:
                        if st.button("🗑️ Clear Cache", type="secondary"):
                            if st.session_state.get('confirm_clear_cache', False):
                                with st.spinner("🗑️ Clearing model cache..."):
                                    try:
                                        if st.session_state.vector_manager.clear_model_cache():
                                            st.success("✅ Model cache cleared successfully!")
                                            st.session_state['confirm_clear_cache'] = False
                                            time.sleep(1)
                                            st.rerun()
                                        else:
                                            st.error("❌ Failed to clear cache")
                                    except Exception as e:
                                        st.error(f"❌ Error clearing cache: {e}")
                            else:
                                st.session_state['confirm_clear_cache'] = True
                                st.warning("⚠️ Click again to confirm cache deletion")

                    with col4:
                        # Download cache report
                        cache_report = {
                            "timestamp": datetime.now().isoformat(),
                            "cache_info": cache_info,
                            "system_info": {
                                "python_version": sys.version,
                                "platform": sys.platform
                            }
                        }

                        cache_report_json = json.dumps(cache_report, indent=2, default=str)
                        st.download_button(
                            "📥 Download Report",
                            data=cache_report_json,
                            file_name=f"cache_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json"
                        )

                    # Cache Tips
                    st.info("""
                    💡 **Cache Management Tips:**
                    • **Preload Models**: Download all required models once for faster future use
                    • **Monitor Size**: Keep an eye on cache size, especially on systems with limited storage
                    • **Clear When Needed**: Clear cache if you encounter model-related errors or want to free space
                    • **First Run**: Initial model downloads may take 5-10 minutes but subsequent runs will be much faster
                    """)

                except Exception as e:
                    st.error(f"❌ Error loading cache information: {e}")
                    st.write("Cache management unavailable")

            else:
                st.warning("⚠️ Vector manager not initialized. Cache management unavailable.")

            st.markdown('</div>', unsafe_allow_html=True)

        # ============================================================================
        # VECTORSTORE MANAGEMENT SECTION
        # ============================================================================
        st.subheader("📚 Vectorstore Management")

        # Refresh button
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🔄 Refresh Vectorstore List"):
                self._refresh_vectorstore_list()
                st.success("✅ Vectorstore list refreshed!")

        with col2:
            # Quick stats if we have vectorstores
            if st.session_state.vectorstores_list:
                total_vectorstores = len(st.session_state.vectorstores_list)
                total_files = sum(len(db.get('processed_files', [])) for db in st.session_state.vectorstores_list)
                total_chunks = sum(db.get('total_chunks', 0) for db in st.session_state.vectorstores_list)
                total_tables = sum(db.get('total_tables', 0) for db in st.session_state.vectorstores_list)
                total_images = sum(db.get('total_images', 0) for db in st.session_state.vectorstores_list)

                st.write(
                    f"📊 **Overview:** {total_vectorstores} vectorstores • {total_files} files • {total_chunks} chunks • {total_tables} tables • {total_images} images")

        # Display vectorstores
        if st.session_state.vectorstores_list:
            st.write(f"### 📂 Available Vectorstores ({len(st.session_state.vectorstores_list)})")

            # Category filter
            categories = list(set(db.get('category', 'Unknown') for db in st.session_state.vectorstores_list))
            if len(categories) > 1:
                selected_category = st.selectbox(
                    "Filter by Category:",
                    ["All"] + sorted(categories),
                    key="category_filter"
                )

                if selected_category != "All":
                    filtered_vectorstores = [db for db in st.session_state.vectorstores_list
                                             if db.get('category', 'Unknown') == selected_category]
                else:
                    filtered_vectorstores = st.session_state.vectorstores_list
            else:
                filtered_vectorstores = st.session_state.vectorstores_list

            # Sort options
            sort_options = {
                "Created (Newest First)": lambda x: x.get('created_timestamp', ''),
                "Created (Oldest First)": lambda x: x.get('created_timestamp', ''),
                "Name (A-Z)": lambda x: x.get('name', '').lower(),
                "Name (Z-A)": lambda x: x.get('name', '').lower(),
                "Size (Largest First)": lambda x: x.get('database_size_mb', 0),
                "Size (Smallest First)": lambda x: x.get('database_size_mb', 0)
            }

            sort_by = st.selectbox("Sort by:", list(sort_options.keys()), key="sort_vectorstores")

            reverse_sort = sort_by in ["Created (Newest First)", "Name (Z-A)", "Size (Largest First)"]
            sorted_vectorstores = sorted(filtered_vectorstores, key=sort_options[sort_by], reverse=reverse_sort)

            # Display each vectorstore
            for i, db_info in enumerate(sorted_vectorstores):
                with st.expander(
                        f"📂 {db_info.get('name', 'Unknown')} "
                        f"({db_info.get('category', 'Unknown')}) • "
                        f"{len(db_info.get('processed_files', []))} files • "
                        f"{db_info.get('database_size_mb', 0):.1f} MB",
                        expanded=False
                ):
                    # Vectorstore details in columns
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.write("**📋 Basic Information:**")
                        st.write(f"• **Name:** {db_info.get('name', 'Unknown')}")
                        st.write(f"• **Category:** {db_info.get('category', 'Unknown')}")
                        st.write(f"• **Files:** {len(db_info.get('processed_files', []))}")
                        st.write(f"• **Chunks:** {db_info.get('total_chunks', 0):,}")
                        st.write(f"• **Languages:** {', '.join(db_info.get('languages', ['Unknown']))}")
                        st.write(f"• **Size:** {db_info.get('database_size_mb', 0):.1f} MB")

                    with col2:
                        st.write("**🎨 Multimodal Content:**")
                        st.write(f"• **📊 Tables:** {db_info.get('total_tables', 0):,}")
                        st.write(f"• **🖼️ Images:** {db_info.get('total_images', 0):,}")

                        multimodal_stats = db_info.get('multimodal_stats', {})
                        if multimodal_stats:
                            st.write(f"• **With tables:** {multimodal_stats.get('chunks_with_tables', 0):,} chunks")
                            st.write(f"• **With images:** {multimodal_stats.get('chunks_with_images', 0):,} chunks")
                            st.write(f"• **With both:** {multimodal_stats.get('chunks_with_both', 0):,} chunks")

                        # Calculate multimodal percentage
                        total_chunks = db_info.get('total_chunks', 0)
                        if total_chunks > 0:
                            multimodal_chunks = multimodal_stats.get('chunks_with_tables', 0) + multimodal_stats.get(
                                'chunks_with_images', 0) - multimodal_stats.get('chunks_with_both', 0)
                            multimodal_percent = (multimodal_chunks / total_chunks) * 100
                            st.write(f"• **Multimodal ratio:** {multimodal_percent:.1f}%")

                    with col3:
                        st.write("**⏰ Metadata:**")
                        created_time = db_info.get('created_timestamp', 'Unknown')
                        if created_time != 'Unknown':
                            try:
                                from datetime import datetime
                                dt = datetime.fromisoformat(created_time.replace('Z', '+00:00'))
                                formatted_time = dt.strftime('%Y-%m-%d %H:%M')
                                st.write(f"• **Created:** {formatted_time}")
                            except:
                                st.write(f"• **Created:** {created_time}")
                        else:
                            st.write(f"• **Created:** {created_time}")

                        processing_time = db_info.get('processing_time', 0)
                        st.write(f"• **Processing time:** {processing_time:.1f}s")

                        # File list
                        files = db_info.get('processed_files', [])
                        if files:
                            st.write("• **Files processed:**")
                            for file in files[:3]:  # Show first 3 files
                                st.write(f"  - {file}")
                            if len(files) > 3:
                                st.write(f"  ... and {len(files) - 3} more")

                    # Action buttons
                    st.write("**🎯 Actions:**")
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        if st.button("🔍 Select & Use", key=f"select_{i}"):
                            st.session_state.current_vectorstore = db_info.get('path')
                            st.success(f"✅ Selected: {db_info.get('name')}")
                            time.sleep(1)
                            st.rerun()

                    with col2:
                        if st.button("📊 Detailed Stats", key=f"stats_{i}"):
                            self._show_detailed_stats(db_info.get('path'))

                    with col3:
                        if st.button("💾 Export Info", key=f"export_{i}"):
                            export_data = {
                                "vectorstore_info": db_info,
                                "export_timestamp": datetime.now().isoformat(),
                                "export_type": "vectorstore_metadata"
                            }

                            export_json = json.dumps(export_data, indent=2, default=str)
                            st.download_button(
                                "📥 Download JSON",
                                data=export_json,
                                file_name=f"vectorstore_{db_info.get('name', 'unknown')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json",
                                key=f"download_{i}"
                            )

                    with col4:
                        if st.button("🗑️ Delete", key=f"delete_{i}", type="secondary"):
                            if st.session_state.get(f'confirm_delete_{i}', False):
                                try:
                                    import shutil
                                    db_path = db_info.get('path')
                                    if db_path and os.path.exists(db_path):
                                        shutil.rmtree(db_path)
                                        st.success(f"✅ Deleted: {db_info.get('name')}")
                                        self._refresh_vectorstore_list()
                                        st.session_state[f'confirm_delete_{i}'] = False
                                        time.sleep(1)
                                        st.rerun()
                                    else:
                                        st.error("❌ Vectorstore path not found")
                                except Exception as e:
                                    st.error(f"❌ Failed to delete: {e}")
                            else:
                                st.session_state[f'confirm_delete_{i}'] = True
                                st.warning("⚠️ Click again to confirm deletion")

                    # Current selection indicator
                    if st.session_state.current_vectorstore == db_info.get('path'):
                        st.success("✅ **Currently selected vectorstore**")

        else:
            st.info("📭 No multimodal vectorstores found. Create one in the 'Upload & Process' tab.")

            # Quick start guide for empty state
            with st.expander("🚀 Quick Start Guide", expanded=True):
                st.markdown("""
                **Create your first multimodal vectorstore:**

                1. **📁 Prepare PDFs** containing:
                   - 📝 Text content (manuals, documentation)
                   - 📊 Tables (specifications, data)
                   - 🖼️ Images (diagrams, charts, screenshots)

                2. **📤 Go to Upload & Process tab**

                3. **⬆️ Upload your PDFs** and enter a name

                4. **🔨 Click Process** - the system will automatically:
                   - Extract all text content with proper structure
                   - Parse and structure tables for searchability
                   - Extract and encode images with descriptions
                   - Create semantic chunks with multimodal context
                   - Build vector embeddings for similarity search

                5. **🔍 Query your content** using natural language in Dutch or English

                6. **📊 Manage everything** here in this tab!

                **🎯 Pro Tips:**
                - Use descriptive names for your vectorstores
                - Group related documents in the same vectorstore
                - The system works best with PDFs that have clear structure
                - Images and tables are automatically described and made searchable
                """)

        # ============================================================================
        # SYSTEM STATUS SECTION
        # ============================================================================
        st.subheader("🖥️ System Status")

        with st.container():
            st.markdown('<div class="multimodal-container">', unsafe_allow_html=True)

            if st.session_state.vector_manager:
                try:
                    # Get system stats
                    system_stats = st.session_state.vector_manager.get_statistics()
                    system_info = system_stats.get('system', {})

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        device = system_info.get('device', 'unknown')
                        st.metric("Compute Device", device.upper(), delta="GPU" if "cuda" in device else "CPU")

                    with col2:
                        multimodal_enabled = system_info.get('multimodal_enabled', False)
                        st.metric("Multimodal Support", "Enabled" if multimodal_enabled else "Disabled",
                                  delta="Active" if multimodal_enabled else "Inactive")

                    with col3:
                        extract_images = system_info.get('extract_images', False)
                        st.metric("Image Extraction", "On" if extract_images else "Off",
                                  delta="Ready" if extract_images else "Disabled")

                    with col4:
                        include_tables = system_info.get('include_tables', False)
                        st.metric("Table Processing", "On" if include_tables else "Off",
                                  delta="Ready" if include_tables else "Disabled")

                    # System capabilities
                    with st.expander("🔧 System Capabilities", expanded=False):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**✅ Enabled Features:**")
                            features = []
                            if system_info.get('multimodal_enabled'): features.append("📊 Multimodal Processing")
                            if system_info.get('extract_images'): features.append("🖼️ Image Extraction")
                            if system_info.get('include_tables'): features.append("📋 Table Processing")

                            for feature in features:
                                st.write(f"• {feature}")

                            if not features:
                                st.write("• Basic text processing only")

                        with col2:
                            st.write("**🖥️ System Information:**")
                            st.write(f"• **Compute device:** {system_info.get('device', 'unknown')}")
                            st.write(f"• **Python version:** {sys.version.split()[0]}")
                            st.write(f"• **Platform:** {sys.platform}")

                            # Check for optional dependencies
                            try:
                                import torch
                                st.write(f"• **PyTorch:** {torch.__version__}")
                            except ImportError:
                                st.write("• **PyTorch:** Not available")

                            try:
                                import PIL
                                st.write(f"• **PIL:** {PIL.__version__}")
                            except ImportError:
                                st.write("• **PIL:** Not available")

                except Exception as e:
                    st.error(f"❌ Error loading system status: {e}")

            else:
                st.warning("⚠️ System information unavailable - vector manager not initialized")

            st.markdown('</div>', unsafe_allow_html=True)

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
            st.error(f"Error loading detailed stats: {e}")


def main():
    """Main application entry point."""
    app = StreamlitRAG()
    app.run()


if __name__ == "__main__":
    main()