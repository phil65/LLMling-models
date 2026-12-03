"""Model configuration.

This is a lightweight config-only package for fast imports.
For the actual models, use `from llmling_models import ...`.
"""

from llmling_models_config.configs import (
    AnyModelConfig,
    AnthropicModelConfig,
    BaseModelConfig,
    FallbackModelConfig,
    FunctionModelConfig,
    GeminiModelConfig,
    ImportModelConfig,
    ModelSettings,
    OpenAICompatibleModelConfig,
    OpenAIModelConfig,
    OpenRouterModelConfig,
    StringModelConfig,
    TestModelConfig,
)


__all__ = [
    "AnthropicModelConfig",
    "AnyModelConfig",
    "BaseModelConfig",
    "FallbackModelConfig",
    "FunctionModelConfig",
    "GeminiModelConfig",
    "ImportModelConfig",
    "ModelSettings",
    "OpenAICompatibleModelConfig",
    "OpenAIModelConfig",
    "OpenRouterModelConfig",
    "StringModelConfig",
    "TestModelConfig",
]
