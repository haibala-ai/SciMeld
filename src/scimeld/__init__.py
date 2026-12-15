"""SciMeld and portable baselines for caller-supplied tools."""

from .api import run
from .interfaces import ToolCatalog
from .models.client import OpenAICompatible
from .models.embeddings import Embeddings

__all__ = ["Embeddings", "OpenAICompatible", "ToolCatalog", "run"]
