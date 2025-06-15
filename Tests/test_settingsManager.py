#!/usr/bin/env python3
"""
Simple Unit Test for SettingsManager
Just the essential tests to verify it's working
"""

import unittest
import tempfile
import shutil
import os
import json
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.utils.SettingsManager import get_settings, SettingsManager
except ImportError:
    try:
        from src.core.SettingsManager import get_settings, SettingsManager
    except ImportError:
        print("❌ SettingsManager not found")
        sys.exit(1)


class TestSettingsManager(unittest.TestCase):
    """Simple tests for SettingsManager."""

    def setUp(self):
        """Set up test directory."""
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()

    def tearDown(self):
        """Clean up."""
        os.chdir(self.original_cwd)
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_default_settings_load(self):
        """Test that default settings load correctly."""
        settings = SettingsManager()

        # Check key settings exist
        self.assertIn("device", settings.settings)
        self.assertIn("chunk_size", settings.settings)
        self.assertIn("batch_size", settings.settings)
        self.assertGreater(len(settings.settings), 50)  # Should have many settings

    def test_file_loading(self):
        """Test loading from settings.json file."""
        # Create test settings
        test_settings = {
            "device": "cpu",
            "batch_size": 64,
            "test_setting": "test_value"
        }

        # Save to file
        settings_file = Path(self.test_dir) / "settings.json"
        with open(settings_file, 'w') as f:
            json.dump(test_settings, f)

        # Load settings
        os.chdir(self.test_dir)
        settings = SettingsManager()

        # Check file settings loaded
        self.assertEqual(settings["device"], "cpu")
        self.assertEqual(settings["batch_size"], 64)
        self.assertEqual(settings["test_setting"], "test_value")

    def test_get_global_settings(self):
        """Test global settings function."""
        settings = get_settings()

        self.assertIsNotNone(settings)
        self.assertIn("device", settings.settings)

    def test_dict_access(self):
        """Test dict-like access."""
        settings = SettingsManager()

        # Test getting values
        device = settings["device"]
        self.assertIsNotNone(device)

        # Test setting values
        settings["test_key"] = "test_value"
        self.assertEqual(settings["test_key"], "test_value")

        # Test membership
        self.assertTrue("device" in settings)

    def test_update_settings(self):
        """Test updating settings."""
        settings = SettingsManager()

        # Update single setting
        settings.update("device", "test_device")
        self.assertEqual(settings["device"], "test_device")

        # Update multiple settings
        updates = {"batch_size": 999, "new_setting": "value"}
        settings.update_multiple(updates)
        self.assertEqual(settings["batch_size"], 999)
        self.assertEqual(settings["new_setting"], "value")


if __name__ == '__main__':
    print("🧪 Running Simple SettingsManager Tests")

    # Run tests
    unittest.main(verbosity=2, exit=False)

    print("\n✅ Tests completed!")