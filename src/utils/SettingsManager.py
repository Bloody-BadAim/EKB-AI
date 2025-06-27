#!/usr/bin/env python3
"""
Settings Manager with JSON loading and intelligent defaults
Handles settings.json loading with fallbacks for all RAG components
"""

import json
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch

logger = logging.getLogger(__name__)


class SettingsManager:
    """Centralized settings management with JSON loading and smart defaults."""

    # Default settings for the entire RAG system
    DEFAULT_SETTINGS = {
        # ===== CORE PROCESSING =====
        "chunk_size": 3072,
        "chunk_overlap": 800,
        "nr_of_workers": min(8, os.cpu_count() or 4),
        "parallel_processing": True,
        "memory_efficient": True,

        # ===== CONTENT EXTRACTION =====
        "include_tables": True,
        "include_images": True,
        "include_headers": True,
        "include_footers": False,
        "extract_toc": True,
        "preserve_structure": True,
        "extract_coordinates": True,

        # ===== LANGUAGE AND PROCESSING =====
        "language": "auto",
        "auto_detect_language": True,
        "normalize_language_specific": True,
        "multilingual_embeddings": True,

        # ===== UNSTRUCTURED STRATEGY =====
        "ocr_strategy": "auto",
        "hi_res_model_name": "yolox",
        "strategy_auto_selection": True,
        "pdf_infer_table_structure": True,
        "extract_image_block_types": ["Image", "Table"],

        # ===== QUALITY AND OPTIMIZATION =====
        "clean_text": True,
        "smart_chunking": True,
        "quality_threshold": 0.7,
        "enable_deduplication": True,
        "similarity_threshold_dedup": 0.95,
        "similarity_threshold": 0.95,

        # ===== PERFORMANCE AND CACHING =====
        "enable_caching": True,
        "cache_processed_pdfs": True,
        "cache_embeddings_to_disk": True,
        "prefetch_embeddings": False,
        "use_memory_mapping": True,
        "enable_compression": True,
        "smart_batching": True,
        "cache_directory": "cache",

        # ===== EMBEDDINGS SETTINGS =====
        "embeddings_model_path": "sentence-transformers/all-MiniLM-L6-v2",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "batch_size": 128 if torch.cuda.is_available() else 32,
        "normalize_embeddings": True,
        "embedding_precision": "float32",
        "chunk_processing_batch_size": 200,

        # ===== DATABASE SETTINGS =====
        "database_directory": "pdf--faiss-databases",
        "incremental_indexing": True,
        "performance_monitoring": True,

        # ===== IMAGE PROCESSING =====
        "extract_images": True,
        "image_min_size": [50, 50],
        "image_max_size": [2000, 2000],
        "extract_image_text": True,
        "image_formats": ["PNG", "JPEG", "JPG"],
        "image_quality": 85,

        # ===== LLM SETTINGS =====
        "LLM_model_path": "Models/LLM_models",
        "LLM_name": "llama-3-neural-chat-v1-8b-Q4_K_M.gguf",
        "max_tokens": 1024,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "n_ctx": 8192,
        "n_gpu_layers": 33 if torch.cuda.is_available() else 0,
        "n_batch": 1024,

        # ===== RETRIEVER SETTINGS =====
        "retriever_search_type": "similarity_score_threshold",
        "retriever_k_value": 5,
        "retriever_score_threshold": 0.2,
        "max_workers": min(8, os.cpu_count() or 4),

        # ===== SYSTEM PROMPT =====
        "system_prompt": "You are an advanced retrieval augmented generation assistant specialized in user manuals and technical documentation. You provide accurate, step-by-step instructions based on the retrieved information. When answering questions about Dutch or English user manuals, maintain the language preference of the user while providing comprehensive guidance. Structure your responses clearly with numbered steps when appropriate, and reference specific sections or pages when available in the source material.",

        # ===== ANSWER SETTINGS =====
        "answer_is_only_context": False,
        "enable_multilingual_responses": True,
        "preserve_source_language": True,

        # ===== STREAMLIT INTERFACE =====
        "streamlit_theme": "dark",
        "max_upload_size_mb": 200,
        "display_progress_bars": True,
        "enable_file_preview": True,
        "auto_refresh_databases": True,
        "result_pagination": True,
        "results_per_page": 10,

        # ===== SAFETY AND VALIDATION =====
        "content_filtering": True,
        "malware_scanning": False,
        "file_size_limit_mb": 100,
        "supported_languages": ["nl", "en"],
        "validation_checks": True,

        # ===== FALLBACK SETTINGS =====
        "fallback_strategy": "graceful_degradation",
        "min_content_length": 50,
        "max_retries": 3,
        "timeout_seconds": 300,
        "error_recovery": True,

        # ===== LOGGING =====
        "log_level": "INFO",
        "enable_metrics": True,
        "detailed_error_logging": True,
        "performance_profiling": False,
    }

    def __init__(self, settings_file: Optional[Union[str, Path]] = None):
        """
        Initialize settings manager.

        Args:
            settings_file: Path to settings.json file. If None, looks for settings.json in current directory and parent directories.
        """
        self.settings_file = self._find_settings_file(settings_file)
        self.settings = self._load_settings()

    def _find_settings_file(self, settings_file: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Find settings.json file in current or parent directories."""
        if settings_file:
            path = Path(settings_file)
            logger.debug(f"Explicit settings file provided: {path}")
            if path.exists():
                logger.debug(f"Explicit settings file exists: {path}")
                return path
            else:
                logger.warning(f"Specified settings file not found: {settings_file}")

        # Get the directory where SettingsManager.py is located
        current_file_dir = Path(__file__).resolve().parent  # src/utils/
        logger.debug(f"SettingsManager file location: {current_file_dir}")

        # Check in the parent directory of SettingsManager (src/)
        src_settings = current_file_dir.parent / "settings.json"
        logger.debug(f"Checking src/settings.json at: {src_settings}")
        if src_settings.exists():
            logger.info(f"Found settings.json at: {src_settings}")
            return src_settings

        # Check in project root (parent of src/)
        project_root_settings = current_file_dir.parent.parent / "settings.json"
        logger.debug(f"Checking project root settings.json at: {project_root_settings}")
        if project_root_settings.exists():
            logger.info(f"Found settings.json at: {project_root_settings}")
            return project_root_settings

        # Look for settings.json in current working directory and up to 3 parent directories
        current_dir = Path.cwd()
        logger.debug(f"Starting search from current directory: {current_dir}")

        for i in range(4):  # Current + 3 parents
            settings_path = current_dir / "settings.json"
            logger.debug(f"Checking for settings.json at: {settings_path}")

            if settings_path.exists():
                logger.info(f"Found settings.json at: {settings_path}")
                return settings_path

            current_dir = current_dir.parent
            logger.debug(f"Moving to parent directory: {current_dir}")

        logger.info("No settings.json found in any search locations")
        return None

    def _load_settings(self) -> Dict[str, Any]:
        """Load settings from JSON file with defaults fallback."""
        # Start with defaults as base
        settings = self.DEFAULT_SETTINGS.copy()

        logger.debug(f"Starting with defaults - chunk_size: {settings.get('chunk_size')}")

        if self.settings_file and self.settings_file.exists():
            try:
                with open(self.settings_file, 'r', encoding='utf-8') as f:
                    file_settings = json.load(f)

                # Filter out comment keys (starting with //) from file settings
                clean_file_settings = {k: v for k, v in file_settings.items()
                                       if not k.startswith("//")}

                logger.debug(f"Loaded from file - chunk_size: {clean_file_settings.get('chunk_size', 'NOT FOUND')}")

                # OVERRIDE defaults with file settings (this is the key fix)
                settings.update(clean_file_settings)

                logger.debug(f"After file override - chunk_size: {settings.get('chunk_size')}")

                # Log which settings were loaded vs defaulted
                file_keys = set(clean_file_settings.keys())
                default_keys = set(self.DEFAULT_SETTINGS.keys())

                new_from_file = file_keys - default_keys
                if new_from_file:
                    logger.info(f"New settings from file: {new_from_file}")

                using_defaults = default_keys - file_keys
                if using_defaults:
                    logger.debug(f"Using defaults for: {list(using_defaults)[:5]}...")  # Show first 5

            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in settings file {self.settings_file}: {e}")
                logger.info("Using default settings")
            except Exception as e:
                logger.error(f"Error loading settings file {self.settings_file}: {e}")
                logger.info("Using default settings")
        else:
            logger.info("Using default settings (no settings.json found)")

        logger.debug(f"Before intelligent defaults - chunk_size: {settings.get('chunk_size')}")

        # Apply intelligent defaults based on system capabilities
        settings = self._apply_intelligent_defaults(settings)

        logger.debug(f"Final chunk_size: {settings.get('chunk_size')}")

        return settings

    def _apply_intelligent_defaults(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """Apply intelligent defaults based on system capabilities."""

        # Auto-detect CUDA and adjust settings
        if torch.cuda.is_available():
            if settings["device"] == "auto":
                settings["device"] = "cuda"
            # Increase batch size for GPU
            if settings["batch_size"] == "auto":
                settings["batch_size"] = 128
            # Enable GPU layers for LLM
            if settings["n_gpu_layers"] == "auto":
                settings["n_gpu_layers"] = 33
        else:
            if settings["device"] in ["auto", "cuda"]:
                settings["device"] = "cpu"
                logger.info("CUDA not available, using CPU")
            # Reduce batch size for CPU
            if settings["batch_size"] == "auto":
                settings["batch_size"] = 32
            # Disable GPU layers
            if settings["n_gpu_layers"] == "auto":
                settings["n_gpu_layers"] = 0

        # Adjust workers based on CPU count
        if settings["nr_of_workers"] == "auto":
            settings["nr_of_workers"] = min(8, os.cpu_count() or 4)
        if settings["max_workers"] == "auto":
            settings["max_workers"] = min(8, os.cpu_count() or 4)

        # Create directories if they don't exist
        for dir_key in ["database_directory", "cache_directory"]:
            if dir_key in settings and settings[dir_key]:
                Path(settings[dir_key]).mkdir(parents=True, exist_ok=True)

        return settings

    def get(self, key: str, default: Any = None) -> Any:
        """Get a setting value with optional default."""
        return self.settings.get(key, default)

    def get_section(self, prefix: str) -> Dict[str, Any]:
        """Get all settings that start with a prefix (e.g., 'image_')."""
        return {k: v for k, v in self.settings.items() if k.startswith(prefix)}

    def update(self, key: str, value: Any) -> None:
        """Update a setting value."""
        self.settings[key] = value

    def update_multiple(self, updates: Dict[str, Any]) -> None:
        """Update multiple settings at once."""
        self.settings.update(updates)

    def save(self, file_path: Optional[Union[str, Path]] = None) -> bool:
        """
        Save current settings to JSON file.

        Args:
            file_path: Path to save to. If None, uses the original settings file.

        Returns:
            True if saved successfully, False otherwise.
        """
        target_file = Path(file_path) if file_path else self.settings_file

        if not target_file:
            target_file = Path("settings.json")

        try:
            # Filter out comment keys (start with "//")
            save_settings = {k: v for k, v in self.settings.items() if not k.startswith("//")}

            with open(target_file, 'w', encoding='utf-8') as f:
                json.dump(save_settings, f, indent=4, ensure_ascii=False)

            logger.info(f"Settings saved to {target_file}")
            return True

        except Exception as e:
            logger.error(f"Failed to save settings to {target_file}: {e}")
            return False

    def create_example_file(self, file_path: str = "settings_example.json") -> bool:
        """Create an example settings file with all available options."""
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.DEFAULT_SETTINGS, f, indent=4, ensure_ascii=False)

            logger.info(f"Example settings file created: {file_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to create example settings file: {e}")
            return False

    def validate_settings(self) -> Dict[str, Any]:
        """Validate current settings and return validation results."""
        issues = []
        warnings = []

        # Check required directories
        for dir_key in ["database_directory", "cache_directory"]:
            if dir_key in self.settings:
                dir_path = Path(self.settings[dir_key])
                if not dir_path.exists():
                    try:
                        dir_path.mkdir(parents=True, exist_ok=True)
                        warnings.append(f"Created missing directory: {dir_path}")
                    except Exception as e:
                        issues.append(f"Cannot create directory {dir_path}: {e}")

        # Check LLM model path
        if "LLM_model_path" in self.settings and "LLM_name" in self.settings:
            model_file = Path(self.settings["LLM_model_path"]) / self.settings["LLM_name"]
            if not model_file.exists():
                warnings.append(f"LLM model file not found: {model_file}")

        # Check device compatibility
        if self.settings.get("device") == "cuda" and not torch.cuda.is_available():
            issues.append("CUDA device specified but not available")

        # Check batch size sanity
        batch_size = self.settings.get("batch_size", 32)
        if batch_size > 512:
            warnings.append(f"Large batch size ({batch_size}) may cause memory issues")

        # Check quality threshold
        quality_threshold = self.settings.get("quality_threshold", 0.7)
        if quality_threshold > 0.9:
            warnings.append(f"Very high quality threshold ({quality_threshold}) may filter out too much content")
        elif quality_threshold < 0.3:
            warnings.append(f"Very low quality threshold ({quality_threshold}) may include poor content")

        return {
            "issues": issues,
            "warnings": warnings,
            "status": "valid" if not issues else "invalid"
        }

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like access: settings['key']"""
        return self.settings[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dict-like assignment: settings['key'] = value"""
        self.settings[key] = value

    def __contains__(self, key: str) -> bool:
        """Allow 'key in settings' checks"""
        return key in self.settings

    def items(self):
        """Allow iteration over settings"""
        return self.settings.items()

    def keys(self):
        """Get all setting keys"""
        return self.settings.keys()

    def values(self):
        """Get all setting values"""
        return self.settings.values()


# Global settings instance (singleton pattern)
_global_settings: Optional[SettingsManager] = None


def get_settings(settings_file: Optional[Union[str, Path]] = None, reload: bool = False) -> SettingsManager:
    """
    Get global settings instance.

    Args:
        settings_file: Path to settings.json file
        reload: Force reload of settings

    Returns:
        SettingsManager instance
    """
    global _global_settings

    if _global_settings is None or reload:
        _global_settings = SettingsManager(settings_file)

    return _global_settings


# Convenience function for components
def load_component_settings(component_name: str, custom_settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load settings for a specific component with custom overrides.

    Args:
        component_name: Name of the component (for logging)
        custom_settings: Custom settings to override defaults

    Returns:
        Combined settings dictionary
    """
    settings_manager = get_settings()
    component_settings = settings_manager.settings.copy()

    if custom_settings:
        component_settings.update(custom_settings)
        logger.debug(f"{component_name}: Applied {len(custom_settings)} custom settings")

    return component_settings