"""LLM-слой: клиенты моделей, роутер ролей, пробы возможностей."""

from .client import (
    LLMAuthError,
    LLMBadOutput,
    LLMError,
    LLMUnavailable,
    ModelSpec,
    build_client,
)
from .router import BudgetExceeded, ProbeResult, Router

__all__ = [
    "LLMAuthError",
    "LLMBadOutput",
    "LLMError",
    "LLMUnavailable",
    "ModelSpec",
    "build_client",
    "BudgetExceeded",
    "ProbeResult",
    "Router",
]
