# 🧾 Class Documentation

## `DocumentProcessor` (DocumentProcessor.py)

**Description:** Streamlined document processor focused on reliable extraction.

### Methods:
- **`__init__(custom_settings)`**
  - Initialize DocumentProcessor with settings.
- **`process_pdf(pdf_file)`**
  - Process PDF and return structured multimodal content.
- **`_extract_content(pdf_stream)`**
  - Extract content from PDF with proper image and table extraction.
- **`_create_multimodal_chunks(elements)`**
  - Create chunks with context-aware image descriptions.
- **`_combine_small_text_elements(elements)`**
  - Combine consecutive small text elements into larger ones.
- **`_improve_image_description(element, surrounding_context, section_context)`**
  - Improve image descriptions with fast pattern matching.
- **`_extract_meaningful_words(text)`**
  - Extract meaningful words from text (filter out model numbers, etc.)
- **`_get_surrounding_context(elements, image_index, context_range)`**
  - Get text from elements before and after the image for context.
- **`_process_table_element(table_element)`**
  - Process a table element into structured format.
- **`_parse_html_table(html_content)`**
  - Parse HTML table to structured format.
- **`_parse_text_table(table_text)`**
  - Parse text table into structured format.
- **`_process_image_element(image_element)`**
  - Process an image element into base64 format.
- **`_clean_text(text)`**
  - Clean text with unstructured cleaners and custom rules.
- **`_detect_language(text)`**
  - Detect document language with better accuracy for Dutch/English/French.

## `UploadedFileMimic` (UploadedFileMimic.py)

**Description:** Represents a file uploaded by the user.

This class mimics a file upload object to be used in processing pipelines.
It can be created from file content bytes or from a BytesIO object.

### Methods:
- **`__init__(name, content, file_id, last_updated, type, size)`**
  - Initialize an UploadedFileMimic instance.

Args:
    name: Name of the file
    content: File content as bytes or BytesIO object
    file_id: Optional ID for the file
    last_updated: Last update timestamp
    type: MIME type of the file
    size: Size of the file in bytes
- **`read()`**
  - Read the file content.
- **`seek(pos)`**
  - Set the file pointer to a specific position.
- **`tell()`**
  - Return the current file position.
- **`_guess_type(filename)`**
  - Guess the MIME type based on file extension.

Args:
    filename: Name of the file
    
Returns:
    MIME type string

## `VectorStoreManager` (VectorStoreManager.py)

**Description:** Streamlined VectorStore manager with multimodal content support.

### Methods:
- **`__init__(custom_settings)`**
  - Initialize VectorStoreManager with multimodal support.
- **`_setup_directories()`**
  - Setup required directories.
- **`get_embeddings_model()`**
  - Get cached embeddings model.
- **`create_vectorstore(name, pdf_files, category)`**
  - Create vectorstore with illegal document filtering.
- **`_process_files_to_chunks(pdf_files)`**
  - Process PDF files into multimodal chunks.
- **`_create_documents(chunks)`**
  - Create FAISS documents with proper metadata serialization.
- **`_serialize_tables(tables)`**
  - Serialize tables for FAISS storage.
- **`_serialize_images(images)`**
  - Serialize images with external storage references.
- **`_ensure_json_serializable(obj)`**
  - Ensure object is JSON serializable.
- **`query_vectorstore(path, query, top_k, language_filter, auto_translate)`**
  - Query vectorstore and retrieve multimodal content.
- **`_load_image_data_store(db_path)`**
  - Load the image data store from disk.
- **`_reconstruct_images(image_refs)`**
  - Reconstruct images with base64 data.
- **`_calculate_relevance(text, query, metadata)`**
  - Calculate relevance score.
- **`_save_metadata(db_path, pdf_files, chunks, start_time)`**
  - Save vectorstore metadata and image data separately.
- **`_format_db_name(name)`**
  - Sanitize and format the database name.
- **`get_statistics(db_path)`**
  - Get comprehensive statistics including enhanced multimodal content.
- **`list_databases()`**
  - Return a list of available FAISS vectorstores with multimodal metadata.
- **`cleanup()`**
  - Clean up resources.

## `Model` (Model.py)

**Description:** No class docstring.

### Methods:
- **`__init__(settings)`**
  - No method docstring.
- **`check_cuda_availability()`**
  - Check if CUDA is available and print the GPU name.
- **`normalize_question(question)`**
  - Ensure the question ends with a question mark.
- **`format_text(text)`**
  - Remove unwanted formatting from the text.
- **`get_vram_usage_windows_screen()`**
  - Get VRAM usage on Windows using nvidia-smi.
- **`initialize_SessionStates(reset, reset_messages)`**
  - Initialize session states for the chatbot.
- **`init_queue(_show_spinner)`**
  - Initialize the queue for question answering.
- **`get_queue()`**
  - Display the queue of users waiting for a response.
- **`init_model(_self)`**
  - Initialize the LLM model with the selected settings.
- **`init_conversation_chain(vectorstore, llm, chat_box)`**
  - Initialize the conversation chain for the chatbot.

## `ConfigManager` (ConfigManager.py)

**Description:** Manages application configuration settings and user data.

This class is responsible for loading, accessing, and modifying
settings and user data from configuration files.

### Methods:
- **`__init__(file_handler)`**
  - Initialize the ConfigManager with a file handler.

Args:
    file_handler (FileHandler, optional): File handler for reading/writing data.
        If None, a new FileHandler instance will be created.
- **`_load_settings(file_path)`**
  - Load settings from the settings file.

Args:
    file_path (str): Path to the settings file.

Returns:
    Dict[str, Any]: Dictionary containing application settings.
- **`_load_users(file_path)`**
  - Load user data from the users file.

Args:
    file_path (str): Path to the users file.

Returns:
    Dict[str, Any]: Dictionary containing user data.
- **`get_setting(key, default)`**
  - Get a setting value by key.

Args:
    key (str): The setting key to retrieve.
    default (Any, optional): Default value if key is not found.

Returns:
    Any: The setting value or default if not found.
- **`get_user(user_id)`**
  - Get user data by user ID.

Args:
    user_id (str): The user ID to retrieve.

Returns:
    Optional[Dict[str, Any]]: User data or None if not found.
- **`save_settings(file_path)`**
  - Save current settings to file.

Args:
    file_path (str): Path to save the settings file.
- **`save_users(file_path)`**
  - Save current user data to file.

Args:
    file_path (str): Path to save the users file.

## `FileHandler` (FileHandler.py)

**Description:** No class docstring.

### Methods:
- **`read_data(file_path)`**
  - Read data from a JSON file with locking.
- **`write_data(data, file_path)`**
  - Write data to a JSON file with atomic writes.
- **`remove_embeddingsname_from_folder(folder)`**
  - Remove the embeddings name from a folder name.
- **`get_embeddingsname_from_folder(folder)`**
  - Extract the embeddings name from a folder name.
- **`add_date_to_string(string)`**
  - Add the current date to a string.
- **`add_embeddingsname_to_string(string, embeddingsname)`**
  - Add the embeddings model name to a string.
- **`is_vectorstore_present(department, vectorstore, database_directory_path)`**
  - Check if a vector store exists in the specified department.
- **`organize_files(uploaded_files)`**
  - Organize files by type (PDF, TXT, other).
- **`get_documents_from_directory(directory_path)`**
  - Recursively collect PDF files from a directory and its subdirectories.
- **`check_documents_streamlit(uploaded_files)`**
  - Check for illegal documents in the uploaded files (Streamlit version).
- **`check_documents(uploaded_files)`**
  - Check for illegal documents in the uploaded files (Non-Streamlit version).
- **`get_last_modification_time(file_path)`**
  - Get the last modification time of a file.
- **`delete_path(path, file, json_file)`**
  - Delete a file or folder at the specified path.

## `VenvManager` (VenvManager.py)

**Description:** No class docstring.

### Methods:
- **`activate_venv(cls)`**
  - No method docstring.

## `SettingsManager` (SettingsManager.py)

**Description:** Centralized settings management with JSON loading and smart defaults.

### Methods:
- **`__init__(settings_file)`**
  - Initialize settings manager.

Args:
    settings_file: Path to settings.json file. If None, looks for settings.json in current directory and parent directories.
- **`_find_settings_file(settings_file)`**
  - Find settings.json file in current or parent directories.
- **`_load_settings()`**
  - Load settings from JSON file with defaults fallback.
- **`_apply_intelligent_defaults(settings)`**
  - Apply intelligent defaults based on system capabilities.
- **`get(key, default)`**
  - Get a setting value with optional default.
- **`get_section(prefix)`**
  - Get all settings that start with a prefix (e.g., 'image_').
- **`update(key, value)`**
  - Update a setting value.
- **`update_multiple(updates)`**
  - Update multiple settings at once.
- **`save(file_path)`**
  - Save current settings to JSON file.

Args:
    file_path: Path to save to. If None, uses the original settings file.

Returns:
    True if saved successfully, False otherwise.
- **`create_example_file(file_path)`**
  - Create an example settings file with all available options.
- **`validate_settings()`**
  - Validate current settings and return validation results.
- **`__getitem__(key)`**
  - Allow dict-like access: settings['key']
- **`__setitem__(key, value)`**
  - Allow dict-like assignment: settings['key'] = value
- **`__contains__(key)`**
  - Allow 'key in settings' checks
- **`items()`**
  - Allow iteration over settings
- **`keys()`**
  - Get all setting keys
- **`values()`**
  - Get all setting values
