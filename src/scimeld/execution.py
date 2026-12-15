"""Call-local state exposed to caller-supplied tool adapters."""

from contextvars import ContextVar

CALL_DIRECTORIES = ContextVar("scimeld_call_directories", default=None)
CALL_CANCEL = ContextVar("scimeld_call_cancel", default=None)
CODE_VALIDATOR = ContextVar("scimeld_code_validator", default=None)
