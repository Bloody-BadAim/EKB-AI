import json
import os

class AppSettings:
    def __init__(self, settings_file='settings.json'):
        self.settings_file = settings_file
        self.settings = {}
        self.exist_settings()

    def exist_settings(self):
        """Check if the settings file exists and load settings."""
        if os.path.exists(self.settings_file):
            with open(self.settings_file, 'r') as f:
                self.settings = json.load(f)
        else:
            print(f"Settings file {self.settings_file} does not exist. Using default settings.")
            self.settings = self.default_settings()  # Define a method to return default settings

    def default_settings(self):
        """Return default settings if the settings file does not exist."""
        return {
            "example_setting": "default_value",
            # Add other default settings as needed
        }

    def get_setting(self, key):
        return self.settings.get(key)

    def set_setting(self, key, value):
        self.settings[key] = value