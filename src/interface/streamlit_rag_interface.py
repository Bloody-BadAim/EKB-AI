#!/usr/bin/env python3
"""
Complete Streamlit RAG System
All-in-one interface: Upload PDFs → Create Vectorstore → Query with Visual Results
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
    """Complete RAG system in Streamlit with upload, processing, and querying."""

    def __init__(self):
        st.set_page_config(
            page_title="Complete RAG System",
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
        .step-container {
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            padding: 1rem;
            margin: 1rem 0;
            background-color: #fafafa;
        }
        .success-box {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            color: #155724;
            padding: 0.75rem;
            border-radius: 0.375rem;
            margin: 1rem 0;
        }
        .info-box {
            background-color: #d1ecf1;
            border: 1px solid #bee5eb;
            color: #0c5460;
            padding: 0.75rem;
            border-radius: 0.375rem;
            margin: 1rem 0;
        }
        </style>
        """, unsafe_allow_html=True)

    def run(self):
        """Main application runner."""
        # Header
        st.markdown("""
        <div class="main-header">
            <h1>🤖 Complete RAG System</h1>
            <p>Upload PDFs → Process → Query with Visual Tables & Images</p>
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
            with st.spinner("🔄 Initializing RAG system..."):
                try:
                    settings = self._load_settings()
                    st.session_state.vector_manager = VectorStoreManager(settings)
                    st.success("✅ RAG system initialized!")
                except Exception as e:
                    st.error(f"❌ Failed to initialize system: {e}")
                    st.stop()

    def _load_settings(self) -> Dict[str, Any]:
        """Load system settings optimized for Streamlit."""
        try:
            settings_path = PROJECT_ROOT / "settings.json"
            if settings_path.exists():
                with open(settings_path, 'r') as f:
                    settings = json.load(f)
            else:
                settings = {}
        except:
            settings = {}

        # Streamlit-optimized defaults
        defaults = {
            "device": "cpu",  # Safer for Streamlit
            "batch_size": 16,
            "enable_caching": True,
            "enable_deduplication": True,
            "auto_detect_language": True,
            "quality_threshold": 0.6,
            "max_workers": 2,  # Conservative for Streamlit
            "include_tables": True,
            "include_images": True,
            "include_headers": True,
        }

        return {**defaults, **settings}

    def _render_upload_tab(self):
        """Render the upload and processing tab."""
        st.header("📤 Upload PDFs and Create Vectorstore")

        # Step 1: Upload Files
        with st.container():
            st.markdown('<div class="step-container">', unsafe_allow_html=True)
            st.subheader("📁 Step 1: Upload PDF Files")

            uploaded_files = st.file_uploader(
                "Choose PDF files",
                type=['pdf'],
                accept_multiple_files=True,
                help="Upload one or more PDF files (user manuals, technical documents, etc.)"
            )

            if uploaded_files:
                st.write(f"📄 {len(uploaded_files)} files selected:")
                for file in uploaded_files:
                    st.write(f"  • {file.name} ({file.size:,} bytes)")

            st.markdown('</div>', unsafe_allow_html=True)

        # Step 2: Configure Vectorstore
        with st.container():
            st.markdown('<div class="step-container">', unsafe_allow_html=True)
            st.subheader("⚙️ Step 2: Configure Vectorstore")

            col1, col2 = st.columns(2)

            with col1:
                vectorstore_name = st.text_input(
                    "Vectorstore Name",
                    value=f"vectorstore_{datetime.now().strftime('%Y%m%d_%H%M')}",
                    help="Give your vectorstore a meaningful name"
                )

            with col2:
                category = st.text_input(
                    "Category",
                    value="user_manuals",
                    help="Organize vectorstores by category"
                )

            st.markdown('</div>', unsafe_allow_html=True)

        # Step 3: Process Files
        with st.container():
            st.markdown('<div class="step-container">', unsafe_allow_html=True)
            st.subheader("🔨 Step 3: Process and Create Vectorstore")

            if uploaded_files and vectorstore_name:
                if st.button("🚀 Process Files and Create Vectorstore", type="primary"):
                    self._process_uploaded_files(uploaded_files, vectorstore_name, category)
            else:
                st.info("Please upload files and enter a vectorstore name first.")

            # Show processing status
            if st.session_state.processing_status:
                st.markdown(st.session_state.processing_status, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

    def _process_uploaded_files(self, uploaded_files, vectorstore_name: str, category: str):
        """Process uploaded files and create vectorstore."""
        try:
            # Convert uploaded files to UploadedFileMimic
            pdf_files = []
            for uploaded_file in uploaded_files:
                # Read file content
                file_content = uploaded_file.read()
                uploaded_file.seek(0)  # Reset for potential re-use

                # Create UploadedFileMimic object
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

            # Step 1: Validate files
            status_text.text("🔍 Validating PDF files...")
            progress_bar.progress(20)

            file_handler = FileHandler()
            legal_files = file_handler.check_documents(pdf_files)

            if len(legal_files) != len(pdf_files):
                st.warning(f"⚠️ Removed {len(pdf_files) - len(legal_files)} non-compliant files")

            if not legal_files:
                st.error("❌ No valid PDF files to process")
                return

            # Step 2: Create vectorstore
            status_text.text("🔨 Processing PDFs and creating vectorstore...")
            progress_bar.progress(40)

            start_time = time.time()

            db_path = st.session_state.vector_manager.create_vectorstore(
                name=vectorstore_name,
                pdf_files=legal_files,
                category=category
            )

            progress_bar.progress(80)

            if db_path:
                # Step 3: Get statistics
                status_text.text("📊 Finalizing...")
                progress_bar.progress(90)

                stats = st.session_state.vector_manager.get_statistics(db_path)
                processing_time = time.time() - start_time

                progress_bar.progress(100)
                status_text.text("✅ Processing complete!")

                # Success message
                st.session_state.processing_status = f'''
                <div class="success-box">
                    <h4>✅ Vectorstore Created Successfully!</h4>
                    <ul>
                        <li><strong>Name:</strong> {vectorstore_name}</li>
                        <li><strong>Location:</strong> {db_path}</li>
                        <li><strong>Files processed:</strong> {len(legal_files)}</li>
                        <li><strong>Total chunks:</strong> {stats.get("database", {}).get("total_chunks", "N/A")}</li>
                        <li><strong>Languages:</strong> {stats.get("database", {}).get("languages", "N/A")}</li>
                        <li><strong>Processing time:</strong> {processing_time:.1f} seconds</li>
                    </ul>
                </div>
                '''

                # Set as current vectorstore
                st.session_state.current_vectorstore = db_path

                # Refresh vectorstore list
                self._refresh_vectorstore_list()

                st.balloons()

            else:
                st.error("❌ Failed to create vectorstore")

        except Exception as e:
            st.error(f"❌ Error processing files: {e}")
            st.exception(e)

    def _render_query_tab(self):
        """Render the query and search tab."""
        st.header("🔍 Query Your Documents")

        # Vectorstore selection
        if not st.session_state.current_vectorstore:
            st.warning(
                "⚠️ No vectorstore selected. Please create one in the 'Upload & Process' tab or select an existing one below.")
            self._render_vectorstore_selector()
            return

        # Current vectorstore info
        with st.expander("📊 Current Vectorstore Info", expanded=False):
            self._display_vectorstore_info()

        # Query interface
        st.subheader("💬 Ask Questions")

        # Query input
        col1, col2 = st.columns([4, 1])

        with col1:
            query = st.text_input(
                "Enter your question:",
                placeholder="e.g., 'Hoe installeer ik de software?' or 'show me tables'",
                help="Ask questions in Dutch or English. The system will auto-translate if needed."
            )

        with col2:
            search_button = st.button("🔍 Search", type="primary")

        # Advanced options
        with st.expander("⚙️ Advanced Search Options", expanded=False):
            col1, col2, col3 = st.columns(3)

            with col1:
                top_k = st.slider("Number of results", 1, 10, 5)

            with col2:
                language_filter = st.selectbox(
                    "Language filter",
                    ["All", "Dutch (nl)", "English (en)"],
                    index=0
                )

            with col3:
                auto_translate = st.checkbox("Auto-translate queries", value=True)

        # Perform search
        if search_button and query:
            self._perform_search(query, top_k, language_filter, auto_translate)

        # Display results
        if st.session_state.query_results:
            self._display_query_results()

    def _render_vectorstore_selector(self):
        """Render vectorstore selection interface."""
        st.subheader("📚 Select Existing Vectorstore")

        if st.button("🔄 Refresh List"):
            self._refresh_vectorstore_list()

        if st.session_state.vectorstores_list:
            # Display available vectorstores
            for i, db_info in enumerate(st.session_state.vectorstores_list):
                with st.container():
                    col1, col2, col3 = st.columns([3, 2, 1])

                    with col1:
                        st.write(f"**{db_info.get('name', 'Unknown')}**")
                        st.caption(f"Category: {db_info.get('category', 'Unknown')}")

                    with col2:
                        st.write(f"📄 {len(db_info.get('processed_files', []))} files")
                        st.write(f"🧩 {db_info.get('total_chunks', 0)} chunks")

                    with col3:
                        if st.button(f"Load", key=f"load_{i}"):
                            st.session_state.current_vectorstore = db_info.get('path')
                            st.success(f"✅ Loaded: {db_info.get('name')}")
                            st.rerun()
        else:
            st.info("No vectorstores found. Create one in the 'Upload & Process' tab.")

    def _refresh_vectorstore_list(self):
        """Refresh the list of available vectorstores."""
        try:
            if st.session_state.vector_manager:
                databases = st.session_state.vector_manager.list_databases()
                st.session_state.vectorstores_list = databases
        except Exception as e:
            st.error(f"Error refreshing vectorstore list: {e}")

    def _display_vectorstore_info(self):
        """Display information about the current vectorstore."""
        try:
            if st.session_state.vector_manager and st.session_state.current_vectorstore:
                stats = st.session_state.vector_manager.get_statistics(st.session_state.current_vectorstore)

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("📄 Files", len(stats.get('database', {}).get('processed_files', [])))

                with col2:
                    st.metric("🧩 Chunks", stats.get('database', {}).get('total_chunks', 0))

                with col3:
                    languages = stats.get('database', {}).get('languages', [])
                    st.metric("🌍 Languages", len(languages))

                with col4:
                    size_mb = stats.get('database_size_mb', 0)
                    st.metric("💾 Size", f"{size_mb:.1f} MB")

                st.caption(f"**Path:** `{st.session_state.current_vectorstore}`")

        except Exception as e:
            st.error(f"Error loading vectorstore info: {e}")

    def _perform_search(self, query: str, top_k: int, language_filter: str, auto_translate: bool):
        """Perform search and store results."""
        try:
            with st.spinner("🔍 Searching through your documents..."):
                # Convert language filter
                lang_filter = None
                if language_filter == "Dutch (nl)":
                    lang_filter = "nl"
                elif language_filter == "English (en)":
                    lang_filter = "en"

                # Perform search
                results = st.session_state.vector_manager.query_vectorstore(
                    path=st.session_state.current_vectorstore,
                    query=query,
                    top_k=top_k,
                    language_filter=lang_filter,
                    auto_translate=auto_translate
                )

                st.session_state.query_results = results
                st.session_state.last_query = query

                if results:
                    st.success(f"✅ Found {len(results)} relevant results")
                else:
                    st.warning("⚠️ No results found. Try different keywords or check your query.")

        except Exception as e:
            st.error(f"❌ Search failed: {e}")
            st.exception(e)

    def _display_query_results(self):
        """Display search results with visual tables and images."""
        st.header("📋 Search Results")

        results = st.session_state.query_results

        # Results summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Total Results", len(results))
        with col2:
            tables_count = sum(len(r.get('tables', [])) for r in results)
            st.metric("📋 Tables Found", tables_count)
        with col3:
            images_count = sum(len(r.get('images', [])) for r in results)
            st.metric("🖼️ Images Found", images_count)

        # Export section
        if tables_count > 0 or images_count > 0:
            with st.expander("💾 Export Results", expanded=False):
                self._render_export_section()

        # Display each result
        for i, result in enumerate(results, 1):
            self._display_single_result(result, i)

    def _display_single_result(self, result: Dict[str, Any], index: int):
        """Display a single search result."""
        with st.container():
            st.markdown("---")

            # Result header
            col1, col2, col3 = st.columns([2, 1, 1])

            with col1:
                st.subheader(f"📄 Result {index}")
                st.caption(f"**Source:** {result['metadata'].get('filename', 'Unknown')}")

            with col2:
                relevance = result.get('relevance', 0)
                st.metric("🎯 Relevance", f"{relevance:.3f}")

            with col3:
                language = result.get('document_language', 'Unknown')
                st.metric("🌍 Language", language)

            # Translation info
            if result.get('original_query') != st.session_state.get('last_query'):
                st.info(
                    f"🔄 Query translated: '{result.get('original_query')}' → '{st.session_state.get('last_query')}'")

            # Content tabs
            tabs = ["📝 Text"]
            if result.get('tables'):
                tabs.append(f"📊 Tables ({len(result['tables'])})")
            if result.get('images'):
                tabs.append(f"🖼️ Images ({len(result['images'])})")

            tab_objects = st.tabs(tabs)

            # Text content
            with tab_objects[0]:
                text_preview = result['text']
                if len(text_preview) > 1500:
                    st.text_area(
                        "Content Preview:",
                        value=text_preview[:1500] + "\n\n... (truncated)",
                        height=300,
                        key=f"text_{index}"
                    )

                    with st.expander("📖 View Full Text"):
                        st.text(text_preview)
                else:
                    st.text_area(
                        "Content:",
                        value=text_preview,
                        height=200,
                        key=f"text_full_{index}"
                    )

            # Tables
            tab_idx = 1
            if result.get('tables'):
                with tab_objects[tab_idx]:
                    self._display_result_tables(result['tables'], index)
                tab_idx += 1

            # Images
            if result.get('images'):
                with tab_objects[tab_idx]:
                    self._display_result_images(result['images'], index)

    def _display_result_tables(self, tables: List[Dict[str, Any]], result_index: int):
        """Display tables in visual format."""
        for i, table in enumerate(tables, 1):
            st.subheader(f"📊 Table {i}")

            if table.get('headers') and table.get('rows'):
                try:
                    # Create DataFrame
                    df = pd.DataFrame(table['rows'], columns=table['headers'])

                    # Display interactive table
                    st.dataframe(df, use_container_width=True, height=300)

                    # Download options
                    col1, col2 = st.columns(2)

                    with col1:
                        csv = df.to_csv(index=False)
                        st.download_button(
                            "📥 Download CSV",
                            data=csv,
                            file_name=f"table_{result_index}_{i}.csv",
                            mime="text/csv",
                            key=f"csv_{result_index}_{i}"
                        )

                    with col2:
                        # Excel download
                        buffer = io.BytesIO()
                        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                            df.to_excel(writer, index=False, sheet_name=f'Table_{i}')

                        st.download_button(
                            "📥 Download Excel",
                            data=buffer.getvalue(),
                            file_name=f"table_{result_index}_{i}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key=f"excel_{result_index}_{i}"
                        )

                except Exception as e:
                    st.error(f"Error displaying table: {e}")
                    st.code(table.get('raw_text', 'No table data'), language='text')
            else:
                # Fallback to raw text
                st.code(table.get('raw_text', 'No table data'), language='text')

            # Table info
            with st.expander(f"ℹ️ Table {i} Details"):
                info = {
                    "Format": table.get('format', 'unknown'),
                    "Headers": len(table.get('headers', [])),
                    "Rows": len(table.get('rows', [])),
                    "Delimiter": table.get('delimiter', 'N/A')
                }
                st.json(info)

    def _display_result_images(self, images: List[Dict[str, Any]], result_index: int):
        """Display image information."""
        for i, image in enumerate(images, 1):
            st.subheader(f"🖼️ Image {i}")

            description = image.get('description', 'No description available')

            # Display in a nice box
            st.markdown(f"""
            <div style="border: 1px solid #ddd; padding: 1rem; border-radius: 0.5rem; background-color: #f8f9fa;">
                <strong>📝 Description:</strong><br>
                {description}
            </div>
            """, unsafe_allow_html=True)

            # Additional info
            if image.get('type'):
                st.caption(f"Type: {image['type']}")

    def _render_export_section(self):
        """Render export options for all results."""
        st.subheader("💾 Export All Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("📊 Export All Tables to Excel"):
                self._export_all_tables()

        with col2:
            if st.button("📄 Export Complete Results (JSON)"):
                self._export_complete_results()

        with col3:
            if st.button("📋 Create Summary Report"):
                self._create_summary_report()

    def _export_all_tables(self):
        """Export all tables to a single Excel file."""
        try:
            results = st.session_state.query_results
            query = st.session_state.get('last_query', 'query')

            buffer = io.BytesIO()

            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                table_count = 0

                for i, result in enumerate(results):
                    if result.get('tables'):
                        for j, table in enumerate(result['tables']):
                            if table.get('headers') and table.get('rows'):
                                table_count += 1

                                # Create DataFrame
                                df = pd.DataFrame(table['rows'], columns=table['headers'])

                                # Sheet name
                                source = result['metadata'].get('filename', f'result_{i + 1}')[:15]
                                sheet_name = f"T{table_count}_{source}"

                                # Write to Excel
                                df.to_excel(writer, sheet_name=sheet_name, index=False)

                if table_count > 0:
                    st.download_button(
                        "📥 Download Excel with All Tables",
                        data=buffer.getvalue(),
                        file_name=f"all_tables_{query.replace(' ', '_')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                    st.success(f"✅ Excel file ready with {table_count} tables!")
                else:
                    st.warning("⚠️ No tables to export")

        except Exception as e:
            st.error(f"❌ Export failed: {e}")

    def _export_complete_results(self):
        """Export complete results to JSON."""
        try:
            export_data = {
                "query": st.session_state.get('last_query', ''),
                "timestamp": datetime.now().isoformat(),
                "vectorstore": st.session_state.current_vectorstore,
                "total_results": len(st.session_state.query_results),
                "results": st.session_state.query_results
            }

            json_str = json.dumps(export_data, indent=2, ensure_ascii=False, default=str)

            st.download_button(
                "📥 Download Complete Results (JSON)",
                data=json_str,
                file_name=f"rag_results_{st.session_state.get('last_query', 'query').replace(' ', '_')}.json",
                mime="application/json"
            )

            st.success("✅ JSON export ready!")

        except Exception as e:
            st.error(f"❌ JSON export failed: {e}")

    def _create_summary_report(self):
        """Create a summary report."""
        try:
            results = st.session_state.query_results
            query = st.session_state.get('last_query', '')

            # Create summary
            summary = f"""
# RAG Query Results Summary

**Query:** {query}
**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Vectorstore:** {st.session_state.current_vectorstore}

## Summary Statistics
- Total Results: {len(results)}
- Tables Found: {sum(len(r.get('tables', [])) for r in results)}
- Images Found: {sum(len(r.get('images', [])) for r in results)}

## Results Overview
"""

            for i, result in enumerate(results, 1):
                summary += f"""
### Result {i}
- **Source:** {result['metadata'].get('filename', 'Unknown')}
- **Relevance:** {result.get('relevance', 0):.3f}
- **Language:** {result.get('document_language', 'Unknown')}
- **Content Preview:** {result['text'][:100]}...
"""

                if result.get('tables'):
                    summary += f"- **Tables:** {len(result['tables'])} found\n"

                if result.get('images'):
                    summary += f"- **Images:** {len(result['images'])} found\n"

            st.download_button(
                "📥 Download Summary Report",
                data=summary,
                file_name=f"summary_report_{query.replace(' ', '_')}.md",
                mime="text/markdown"
            )

            st.success("✅ Summary report ready!")

        except Exception as e:
            st.error(f"❌ Report creation failed: {e}")

    def _render_manage_tab(self):
        """Render the vectorstore management tab."""
        st.header("📊 Manage Vectorstores")

        # Refresh button
        if st.button("🔄 Refresh Vectorstore List"):
            self._refresh_vectorstore_list()

        # Display vectorstores
        if st.session_state.vectorstores_list:
            st.subheader(f"📚 Available Vectorstores ({len(st.session_state.vectorstores_list)})")

            for i, db_info in enumerate(st.session_state.vectorstores_list):
                with st.expander(f"📂 {db_info.get('name', 'Unknown')}", expanded=False):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("**Basic Info:**")
                        st.write(f"• **Category:** {db_info.get('category', 'Unknown')}")
                        st.write(f"• **Files:** {len(db_info.get('processed_files', []))}")
                        st.write(f"• **Chunks:** {db_info.get('total_chunks', 0)}")
                        st.write(f"• **Languages:** {db_info.get('languages', 'Unknown')}")

                    with col2:
                        st.write("**Technical Info:**")
                        st.write(f"• **Size:** {db_info.get('database_size_mb', 0):.1f} MB")
                        st.write(f"• **Created:** {db_info.get('created_timestamp', 'Unknown')}")
                        st.write(f"• **Path:** `{db_info.get('path', 'Unknown')}`")

                    # Action buttons
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        if st.button(f"🔍 Select", key=f"select_{i}"):
                            st.session_state.current_vectorstore = db_info.get('path')
                            st.success(f"✅ Selected: {db_info.get('name')}")
                            st.rerun()

                    with col2:
                        if st.button(f"📊 View Stats", key=f"stats_{i}"):
                            self._show_detailed_stats(db_info.get('path'))

                    with col3:
                        if st.button(f"🗑️ Delete", key=f"delete_{i}"):
                            st.warning("Delete functionality not implemented for safety")
        else:
            st.info("No vectorstores found. Create one in the 'Upload & Process' tab.")

            # Quick create option
            st.subheader("🚀 Quick Start")
            st.markdown("""
            **No vectorstores yet?** Here's how to get started:

            1. Go to the **📤 Upload & Process** tab
            2. Upload some PDF files (user manuals, documents, etc.)
            3. Give your vectorstore a name
            4. Click **🚀 Process Files**
            5. Come back here to query your documents!
            """)

    def _show_detailed_stats(self, db_path: str):
        """Show detailed statistics for a vectorstore."""
        try:
            stats = st.session_state.vector_manager.get_statistics(db_path)
            st.json(stats)
        except Exception as e:
            st.error(f"Error loading detailed stats: {e}")


def main():
    """Main application entry point."""
    app = CompleteStreamlitRAG()
    app.run()


if __name__ == "__main__":
    main()