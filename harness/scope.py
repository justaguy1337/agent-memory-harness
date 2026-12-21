"""Whose request is running: the folder their memory, state and traces live in, and their API keys.

The defaults (this checkout, keys from .env) keep main.py, scripts, eval and tests working unchanged.
The live server sets both per request. Threads don't inherit them: start them with contextvars.copy_context().run.
"""

from contextvars import ContextVar
from pathlib import Path

ROOT: ContextVar[Path] = ContextVar("ROOT", default=Path("."))
KEYS: ContextVar[dict[str, str] | None] = ContextVar("KEYS", default=None)
