from __future__ import annotations


class GlobalException(Exception):
    """The error every operator raises for input it cannot process."""

    def __init__(self, msg: str | None = None):
        super().__init__(msg) if msg is not None else super().__init__()
        self.msg = msg

    def getMessage(self) -> str | None:
        return self.msg
