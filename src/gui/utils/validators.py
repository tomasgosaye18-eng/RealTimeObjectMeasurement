"""
validators.py
=============
Input validation utilities for GUI controls.
"""

import re
from pathlib import Path
from typing import Optional, Tuple, List


class Validators:
    """Static validation methods for user inputs."""
    
    @staticmethod
    def validate_number(
        text: str,
        allow_negative: bool = False,
        allow_float: bool = True,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate numeric input.
        
        Parameters
        ----------
        text : str
            Input text
        allow_negative : bool
            Allow negative numbers
        allow_float : bool
            Allow floating-point numbers
        min_value : Optional[float]
            Minimum allowed value
        max_value : Optional[float]
            Maximum allowed value
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if not text or text.strip() == "":
            return False, "Value is required"
        
        try:
            if allow_float:
                value = float(text)
            else:
                value = int(text)
        except ValueError:
            return False, f"Invalid {'number' if allow_float else 'integer'}"
        
        if not allow_negative and value < 0:
            return False, "Value cannot be negative"
        
        if min_value is not None and value < min_value:
            return False, f"Value must be >= {min_value}"
        
        if max_value is not None and value > max_value:
            return False, f"Value must be <= {max_value}"
        
        return True, None
    
    @staticmethod
    def validate_file_path(
        path: str,
        must_exist: bool = True,
        allowed_extensions: Optional[List[str]] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate file path.
        
        Parameters
        ----------
        path : str
            File path
        must_exist : bool
            Path must exist on filesystem
        allowed_extensions : Optional[List[str]]
            Allowed file extensions (e.g., [".jpg", ".png"])
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if not path or path.strip() == "":
            return False, "File path is required"
        
        p = Path(path)
        
        if must_exist and not p.exists():
            return False, "File does not exist"
        
        if must_exist and not p.is_file():
            return False, "Path is not a file"
        
        if allowed_extensions:
            if p.suffix.lower() not in [ext.lower() for ext in allowed_extensions]:
                ext_str = ", ".join(allowed_extensions)
                return False, f"Invalid file type. Allowed: {ext_str}"
        
        return True, None
    
    @staticmethod
    def validate_directory_path(
        path: str,
        must_exist: bool = True,
        create_if_missing: bool = False
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate directory path.
        
        Parameters
        ----------
        path : str
            Directory path
        must_exist : bool
            Path must exist
        create_if_missing : bool
            Create directory if it doesn't exist
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if not path or path.strip() == "":
            return False, "Directory path is required"
        
        p = Path(path)
        
        if not p.exists():
            if create_if_missing:
                try:
                    p.mkdir(parents=True, exist_ok=True)
                    return True, None
                except Exception as e:
                    return False, f"Could not create directory: {e}"
            elif must_exist:
                return False, "Directory does not exist"
        
        if p.exists() and not p.is_dir():
            return False, "Path is not a directory"
        
        return True, None
    
    @staticmethod
    def validate_range(
        value: float,
        min_val: float,
        max_val: float,
        inclusive: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate value is within range.
        
        Parameters
        ----------
        value : float
            Value to validate
        min_val : float
            Minimum value
        max_val : float
            Maximum value
        inclusive : bool
            Include boundaries
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if inclusive:
            if value < min_val or value > max_val:
                return False, f"Value must be between {min_val} and {max_val}"
        else:
            if value <= min_val or value >= max_val:
                return False, f"Value must be between {min_val} and {max_val} (exclusive)"
        
        return True, None
    
    @staticmethod
    def validate_positive(value: float) -> Tuple[bool, Optional[str]]:
        """
        Validate value is positive.
        
        Parameters
        ----------
        value : float
            Value to validate
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if value <= 0:
            return False, "Value must be positive"
        
        return True, None
    
    @staticmethod
    def validate_odd_number(value: int) -> Tuple[bool, Optional[str]]:
        """
        Validate number is odd.
        
        Parameters
        ----------
        value : int
            Value to validate
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if value % 2 == 0:
            return False, "Value must be odd"
        
        return True, None
    
    @staticmethod
    def validate_confidence(value: float) -> Tuple[bool, Optional[str]]:
        """
        Validate confidence threshold (0.0 - 1.0).
        
        Parameters
        ----------
        value : float
            Confidence value
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        return Validators.validate_range(value, 0.0, 1.0, inclusive=True)
    
    @staticmethod
    def validate_camera_index(index: int) -> Tuple[bool, Optional[str]]:
        """
        Validate camera device index.
        
        Parameters
        ----------
        index : int
            Camera index
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if index < 0:
            return False, "Camera index must be non-negative"
        
        if index > 10:
            return False, "Camera index out of range (0-10)"
        
        return True, None
    
    @staticmethod
    def validate_non_empty(text: str) -> Tuple[bool, Optional[str]]:
        """
        Validate text is not empty.
        
        Parameters
        ----------
        text : str
            Text to validate
            
        Returns
        -------
        Tuple[bool, Optional[str]]
            (is_valid, error_message)
        """
        if not text or text.strip() == "":
            return False, "Value cannot be empty"
        
        return True, None
    
    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """
        Sanitize filename by removing invalid characters.
        
        Parameters
        ----------
        filename : str
            Original filename
            
        Returns
        -------
        str
            Sanitized filename
        """
        # Remove invalid characters
        filename = re.sub(r'[<>:"/\\|?*]', '', filename)
        
        # Replace spaces with underscores
        filename = filename.replace(' ', '_')
        
        # Limit length
        if len(filename) > 200:
            name, ext = Path(filename).stem, Path(filename).suffix
            filename = name[:200-len(ext)] + ext
        
        return filename
