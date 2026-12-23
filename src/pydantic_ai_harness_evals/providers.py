"""Inference provider wiring and open-weight model profile resolution."""

from __future__ import annotations as _annotations

from dataclasses import dataclass, field
from typing import Literal, assert_never
from urllib.parse import urlsplit

from pydantic import SecretStr
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import ModelProfile, ModelProfileSpec
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.vllm import VLLMProvider

__all__ = (
    'InferenceEndpoint',
    'InferenceEngine',
    'create_chat_model',
    'resolve_model_profile',
)

InferenceEngine = Literal['mlx', 'llama-cpp', 'vllm', 'ollama']
"""Supported local and self-hosted inference server engines."""

_BARE_PREFIX_TO_VENDOR: tuple[tuple[tuple[str, ...], str], ...] = (
    (('qwen',), 'qwen'),
    (('gemma',), 'google'),
    (('glm',), 'zai'),
    (('deepseek',), 'deepseek'),
    (('llama', 'meta-llama', 'muse'), 'meta'),
)
"""Maps bare local filenames and community repository names for benchmark-backed open-weight
families onto canonical `<vendor>/<model>` slugs before delegating to
[`OpenAICompatibleProvider.model_profile`][pydantic_ai.providers.openai_compatible.OpenAICompatibleProvider.model_profile].
"""

_ALL_BARE_PREFIXES: tuple[str, ...] = tuple(
    prefix for prefixes, _ in _BARE_PREFIX_TO_VENDOR for prefix in prefixes
)
"""Flattened open-weight family prefixes used to strip GGUF `<Org>_<Model>` prefixes."""


@dataclass(frozen=True, slots=True, kw_only=True)
class InferenceEndpoint:
    """Connection target for a local or self-hosted inference server."""

    engine: InferenceEngine
    """Inference server adapter used to construct the provider."""

    base_url: str
    """Base HTTP(S) API URL for the server (for example `http://127.0.0.1:8082/v1`)."""

    model_name: str
    """Model identifier expected by the target inference server."""

    api_key: str | SecretStr | None = field(default=None, repr=False)
    """Optional API key hidden from `repr` output."""

    def __post_init__(self) -> None:
        """Trim and validate HTTP(S) `base_url` syntax and non-empty `model_name`."""
        trimmed_url = self.base_url.strip()
        parsed_url = urlsplit(trimmed_url)
        if parsed_url.scheme not in {'http', 'https'} or not parsed_url.netloc:
            raise ValueError(f'`base_url` must be a valid HTTP(S) URL, got {self.base_url!r}')
        trimmed_model = self.model_name.strip()
        if not trimmed_model:
            raise ValueError(f'`model_name` must be a non-empty string, got {self.model_name!r}')
        object.__setattr__(self, 'base_url', trimmed_url)
        object.__setattr__(self, 'model_name', trimmed_model)


def resolve_model_profile(model_name: str) -> ModelProfile | None:
    """Resolve an open-weight model profile via `OpenAICompatibleProvider`.

    Local servers such as `llama-server` and `mlx_lm.server` frequently expose
    community repo prefixes like `mlx-community/...`, GGUF `<Org>_<Model>`
    filenames, or bare names like `Qwen3.5-9B-Instruct` instead of a
    canonical `<vendor>/<model>` slug. Normalizing the identifier and always
    delegating to
    [`OpenAICompatibleProvider`][pydantic_ai.providers.openai_compatible.OpenAICompatibleProvider]
    preserves upstream special-token safety flags and gateway-safe family overrides.

    Args:
        model_name: Raw model name or repository slug reported by the server.

    Returns:
        Resolved [`ModelProfile`][pydantic_ai.profiles.ModelProfile] from upstream
        vendor/family maps, or `None`.
    """
    canonical_name = _normalize_for_profile_lookup(model_name)
    return OpenAICompatibleProvider.model_profile(canonical_name)


def create_chat_model(
    endpoint: InferenceEndpoint,
    *,
    profile: ModelProfileSpec | None = None,
) -> OpenAIChatModel:
    """Create an [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] for an endpoint.

    Args:
        endpoint: Validated connection target and inference engine selector.
        profile: Optional override or transform merged onto the provider profile.

    Returns:
        Configured `OpenAIChatModel` wired to the matching upstream provider.
    """
    provider: OpenAICompatibleProvider | VLLMProvider | OllamaProvider
    match endpoint.engine:
        case 'vllm':
            provider = VLLMProvider(base_url=endpoint.base_url, api_key=endpoint.api_key)
        case 'ollama':
            provider = OllamaProvider(base_url=endpoint.base_url, api_key=endpoint.api_key)
        case 'mlx' | 'llama-cpp':
            provider = OpenAICompatibleProvider(
                endpoint.engine,
                base_url=endpoint.base_url,
                api_key=endpoint.api_key,
                profile=resolve_model_profile,
            )
        case _:
            assert_never(endpoint.engine)  # pragma: no cover
    return OpenAIChatModel(endpoint.model_name, provider=provider, profile=profile)


def _normalize_for_profile_lookup(model_name: str) -> str:
    """Normalize local paths, GGUF filenames, and bare names to `<vendor>/<model>` slugs.

    `qwen3-coder` is intentionally left un-hyphenated so local servers do not inherit
    Cerebras's `qwen-3-coder` `supports_forced_tool_choice=False` restriction
    (see the closing review of https://github.com/pydantic/pydantic-ai/pull/6821).
    """
    cleaned = model_name.strip()
    if not cleaned:
        return model_name
    lowered = cleaned.lower()

    # Multi-segment paths (`/models/gguf/Qwen3.5-9B-Instruct-Q4_K_M.gguf`) are local files.
    bare = lowered.rpartition('/')[2]

    # GGUF repackagers prefix filenames as `<Org>_<Model>` (e.g. `bartowski/THUDM_glm-5.3-GGUF`).
    if '_' in bare:
        _, _, suffix_model = bare.partition('_')
        if suffix_model.startswith(_ALL_BARE_PREFIXES):
            bare = suffix_model

    for prefixes, canonical_vendor in _BARE_PREFIX_TO_VENDOR:
        if bare.startswith(prefixes):
            return f'{canonical_vendor}/{bare}'

    # Delegate unrecognized `<vendor>/<model>` slugs directly to `OpenAICompatibleProvider`.
    return cleaned
