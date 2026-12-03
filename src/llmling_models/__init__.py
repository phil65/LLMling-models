"""LLMling-models: main package.

Pydantic-AI models for AgentPool.
"""

from importlib.metadata import version

__version__ = version("llmling-models")
__title__ = "LLMling-models"

__author__ = "Philipp Temminghoff"
__author_email__ = "philipptemminghoff@googlemail.com"
__copyright__ = "Copyright (c) 2024 Philipp Temminghoff"
__license__ = "MIT"
__url__ = "https://github.com/phil65/llmling-models"

from llmling_models.models.function_to_model import function_to_model
from llmling_models.models.helpers import infer_model

__version__ = version("llmling-models")

__all__ = [
    "function_to_model",
    "infer_model",
]
