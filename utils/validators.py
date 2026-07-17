"""
utils/validators.py — Input Validation Helpers
"""

from fastapi import UploadFile, HTTPException
from typing import List


def validate_image_file(
    file: UploadFile,
    max_mb: int,
    allowed_types: List[str],
) -> None:
    """Raise HTTPException 415 if content type not allowed."""
    content_type = file.content_type or ""
    if content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported media type '{content_type}'. "
                f"Allowed: {', '.join(allowed_types)}"
            ),
        )
