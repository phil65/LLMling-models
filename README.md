# LLMling-models

> [!IMPORTANT]
> **This project is archived.** What was left of it moved into
> [AgentPool](https://github.com/phil65/agentpool) 2.19: `infer_model`, `function_to_model` and
> `FixedArgsTestModel` are in `agentpool.llm`, and the model configs (`AnyModelConfig`,
> `OpenAIModelConfig`, `OpenAICompatibleModelConfig`, ...) in `agentpool_config.model_configs`.
> The last release on PyPI is 2.0.0; `main` additionally drops the experimental models
> (input, user-select, delegation, augmented, remote) and was never released.

[![PyPI License](https://img.shields.io/pypi/l/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Package status](https://img.shields.io/pypi/status/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Monthly downloads](https://img.shields.io/pypi/dm/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Distribution format](https://img.shields.io/pypi/format/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Wheel availability](https://img.shields.io/pypi/wheel/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Python version](https://img.shields.io/pypi/pyversions/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Implementation](https://img.shields.io/pypi/implementation/llmling-models.svg)](https://pypi.org/project/llmling-models/)
[![Releases](https://img.shields.io/github/downloads/phil65/llmling-models/total.svg)](https://github.com/phil65/llmling-models/releases)
[![Github Contributors](https://img.shields.io/github/contributors/phil65/llmling-models)](https://github.com/phil65/llmling-models/graphs/contributors)
[![Github Forks](https://img.shields.io/github/forks/phil65/llmling-models)](https://github.com/phil65/llmling-models/forks)
[![Github Issues](https://img.shields.io/github/issues/phil65/llmling-models)](https://github.com/phil65/llmling-models/issues)
[![Github Issues](https://img.shields.io/github/issues-pr/phil65/llmling-models)](https://github.com/phil65/llmling-models/pulls)
[![Github Watchers](https://img.shields.io/github/watchers/phil65/llmling-models)](https://github.com/phil65/llmling-models/watchers)
[![Github Stars](https://img.shields.io/github/stars/phil65/llmling-models)](https://github.com/phil65/llmling-models/stars)
[![Github Repository size](https://img.shields.io/github/repo-size/phil65/llmling-models)](https://github.com/phil65/llmling-models)
[![Github last commit](https://img.shields.io/github/last-commit/phil65/llmling-models)](https://github.com/phil65/llmling-models/commits)
[![Github release date](https://img.shields.io/github/release-date/phil65/llmling-models)](https://github.com/phil65/llmling-models/releases)
[![Github language count](https://img.shields.io/github/languages/count/phil65/llmling-models)](https://github.com/phil65/llmling-models)
[![Github commits this month](https://img.shields.io/github/commit-activity/m/phil65/llmling-models)](https://github.com/phil65/llmling-models)
[![Package status](https://codecov.io/gh/phil65/llmling-models/branch/main/graph/badge.svg)](https://codecov.io/gh/phil65/llmling-models/)
[![PyUp](https://pyup.io/repos/github/phil65/llmling-models/shield.svg)](https://pyup.io/repos/github/phil65/llmling-models/)

[pydantic-ai](https://ai.pydantic.dev/) model configs, an extended `infer_model()`,
`function_to_model()` and a test model with fixed tool arguments. Built for
[AgentPool](https://github.com/phil65/agentpool), but everything works with plain pydantic-ai.

**Documentation:** https://phil65.github.io/LLMling-models/

## Installation

```bash
uv add llmling-models
```

Optional extra: `default`, the full `pydantic-ai` package with all of its providers.

## Quickstart

```python
from pydantic_ai import Agent
from llmling_models import infer_model

# Drop-in replacement for pydantic-ai's model inference, with extra prefixes
model = infer_model("test:Hello from llmling-models")
agent = Agent(model)
result = agent.run_sync("Say hi")
print(result.output)  # Hello from llmling-models
```

## Features

- **Extended `infer_model()`**: extra prefixes (`import:`, `test:`) and comma-separated
  fallback chains; everything else goes to pydantic-ai.
- **`function_to_model()`**: turns a plain (async) callable into a pydantic-ai model.
- **`FixedArgsTestModel`**: pydantic-ai's `TestModel`, calling tools with given arguments.
- **Config models**: `llmling_models_config` holds pydantic configs (`StringModelConfig`,
  `OpenAIModelConfig`, `OpenAICompatibleModelConfig`, `AnthropicModelConfig`, ...) with a `get_model()` factory.

## Extended infer_model

```python
from llmling_models import infer_model

model = infer_model("openai:gpt-4o")  # every pydantic-ai id works, e.g.
model = infer_model("openrouter:anthropic/claude-sonnet-4.5")  # OPENROUTER_API_KEY
model = infer_model("github-copilot:gpt-5")  # GITHUB_COPILOT_API_KEY

model = infer_model("import:my_package.models:MyModel")  # import a Model from a path
model = infer_model("test:Custom response")  # TestModel with fixed output

# Fallback chain: tries models in order
model = infer_model("openai:gpt-4o,anthropic:claude-sonnet-4-5")
```

Providers come from pydantic-ai (`xai:`, `deepseek:`, `github-copilot:`, `openai-codex:`, ...).
The prefixes llmling-models resolved itself were removed; `infer_model` names the replacement:

| Removed prefix | Replacement |
|---|---|
| `grok:` | `xai:` (pydantic-ai's `xai` extra) |
| `copilot:` | `github-copilot:` (token in `GITHUB_COPILOT_API_KEY`) |
| `lm-studio:`, `perplexity:`, `zen:` | `OpenAICompatibleModelConfig` with the service's base URL |
| `input`, `remote_model:`, `remote_input:` | none (the human-input and remote models are gone) |

## Model configs

`llmling_models_config` is a lightweight package of pydantic models for declaring models in
config files:

```python
from llmling_models_config import StringModelConfig

config = StringModelConfig(identifier="openai:gpt-4o-mini", temperature=0.2)
model = config.get_model()
settings = config.get_model_settings()
```

Any OpenAI-compatible service (LM Studio, Perplexity, Requesty, OpenCode Zen, a self-hosted
gateway) is a `type: openai-compatible` config:

```python
from llmling_models_config import OpenAICompatibleModelConfig

config = OpenAICompatibleModelConfig(
    identifier="qwen/qwen3-coder",
    base_url="http://localhost:1234/v1",
    provider_name="lm-studio",
)
model = config.get_model()
```

## License

MIT
