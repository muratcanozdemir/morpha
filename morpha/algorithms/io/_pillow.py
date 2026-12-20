from __future__ import annotations

from ...GlobalException import GlobalException


def pillow():
    """Pillow's ``Image`` and ``ImageOps`` modules, an optional dependency."""
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise GlobalException('image files need Pillow: pip install "morpha[io]"') from error
    return Image, ImageOps
