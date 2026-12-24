from __future__ import annotations
from ._deprecation import deprecated


class GlobalException(Exception):
    """The error every operator raises for input it cannot process."""

    def __init__(self, msg: str | None = None):
        super().__init__(msg) if msg is not None else super().__init__()
        self.msg = msg  # deprecated, like getMessage

    @deprecated("str(error)")
    def getMessage(self) -> str | None:
        """The message, or None.

        Deprecated: use str(error).
        """
        return self.msg
