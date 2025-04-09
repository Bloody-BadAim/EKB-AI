"""
Configuration manager for handling application settings and user data.
"""
from typing import Dict, Any, Optional
from src.data_access.FileHandler import FileHandler


class ConfigManager:
    """
    Manages application configuration settings and user data.

    This class is responsible for loading, accessing, and modifying
    settings and user data from configuration files.
    """

    def __init__(self, file_handler: Optional[FileHandler] = None):
        """
        Initialize the ConfigManager with a file handler.

        Args:
            file_handler (FileHandler, optional): File handler for reading/writing data.
                If None, a new FileHandler instance will be created.
        """
        self.file_handler = file_handler or FileHandler()
        self.settings = self._load_settings()
        self.users = self._load_users()

    def _load_settings(self, file_path: str = "settings.json") -> Dict[str, Any]:
        """
        Load settings from the settings file.

        Args:
            file_path (str): Path to the settings file.

        Returns:
            Dict[str, Any]: Dictionary containing application settings.
        """
        return self.file_handler.read_data(file_path=file_path)

    def _load_users(self, file_path: str = "users.json") -> Dict[str, Any]:
        """
        Load user data from the users file.

        Args:
            file_path (str): Path to the users file.

        Returns:
            Dict[str, Any]: Dictionary containing user data.
        """
        return self.file_handler.read_data(file_path=file_path)

    def get_setting(self, key: str, default: Any = None) -> Any:
        """
        Get a setting value by key.

        Args:
            key (str): The setting key to retrieve.
            default (Any, optional): Default value if key is not found.

        Returns:
            Any: The setting value or default if not found.
        """
        return self.settings.get(key, default)

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get user data by user ID.

        Args:
            user_id (str): The user ID to retrieve.

        Returns:
            Optional[Dict[str, Any]]: User data or None if not found.
        """
        return self.users.get(user_id)

    def save_settings(self, file_path: str = "settings.json") -> None:
        """
        Save current settings to file.

        Args:
            file_path (str): Path to save the settings file.
        """
        self.file_handler.write_data(self.settings, file_path)

    def save_users(self, file_path: str = "users.json") -> None:
        """
        Save current user data to file.

        Args:
            file_path (str): Path to save the users file.
        """
        self.file_handler.write_data(self.users, file_path)