"""Tests for inference provider construction, profiles, and public exports.

These are deterministic unit tests rather than live server recordings: model
profile normalization covers heterogeneous Hugging Face, GGUF, and bare local
identifiers without requiring external inference servers or network access.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass, field

import pytest
from pydantic import SecretStr, TypeAdapter
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer, ModelProfile, merge_profile
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer

import pydantic_ai_harness_evals
import pydantic_ai_harness_evals.cli as cli_pkg
import pydantic_ai_harness_evals.scenarios as scenarios_pkg
from pydantic_ai_harness_evals import (
    InferenceEndpoint,
    create_chat_model,
    resolve_model_profile,
)

_PORT_MLX = 8081
_PORT_LLAMA = 8082
_PORT_VLLM = 8000
_PORT_OLLAMA = 11434
_EXPECTED_MISTRAL_TOOL_CALL_ID_LEN = 9
_EXPORTS_ADAPTER = TypeAdapter(tuple[str, ...])


@dataclass(frozen=True)
class ProfileCase:
    """Expectation bundle for one open-weight model identifier."""

    id: str
    model_name: str
    expected: dict[str, object] = field(default_factory=dict[str, object])
    absent_keys: tuple[str, ...] = ()


_PROFILE_CASES = (
    ProfileCase(
        id='qwen_mlx',
        model_name='mlx-community/Qwen3.5-9B-Instruct-4bit',
        expected={
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'may_tokenize_special_tokens_in_content': True,
        },
    ),
    ProfileCase(
        id='qwen_bare',
        model_name='Qwen3.5-9B-Instruct',
        expected={
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'may_tokenize_special_tokens_in_content': True,
        },
    ),
    ProfileCase(
        id='qwen_coder_gguf',
        model_name='bartowski/Qwen_Qwen3-Coder-30B-GGUF',
        expected={
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        },
        absent_keys=('supports_forced_tool_choice',),
    ),
    ProfileCase(
        id='qwen_coder_hf',
        model_name='Qwen/Qwen3-Coder-30B-A3B',
        expected={
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        },
        absent_keys=('supports_forced_tool_choice',),
    ),
    ProfileCase(
        id='qwen_coder_cerebras',
        model_name='qwen/qwen-3-coder-480b',
        expected={
            'supports_forced_tool_choice': False,
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
        },
    ),
    ProfileCase(
        id='local_gguf_path',
        model_name='/models/gguf/Qwen3.5-9B-Instruct-Q4_K_M.gguf',
        expected={'json_schema_transformer': InlineDefsJsonSchemaTransformer},
    ),
    ProfileCase(
        id='gemma_gguf_repack',
        model_name='bartowski/google_gemma-4-12b-it-GGUF',
        expected={
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_tool_return_schema': True,
        },
    ),
    ProfileCase(
        id='thudm_gguf_repack',
        model_name='bartowski/THUDM_glm-5.3-GGUF',
        expected={'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        absent_keys=('zai_supports_reasoning_effort',),
    ),
    ProfileCase(
        id='anthropic_passthrough',
        model_name='anthropic/claude-sonnet-4',
        expected={
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
        },
    ),
    ProfileCase(
        id='custom_underscore_fallback',
        model_name='custom_unlisted_model',
        expected={'json_schema_transformer': OpenAIJsonSchemaTransformer},
        absent_keys=('tool_call_id_length',),
    ),
    ProfileCase(
        id='whitespace_padded',
        model_name='  Qwen3.5-9B-Instruct  ',
        expected={'json_schema_transformer': InlineDefsJsonSchemaTransformer},
    ),
    ProfileCase(
        id='blank_model_name',
        model_name='   ',
        expected={'json_schema_transformer': OpenAIJsonSchemaTransformer},
    ),
    ProfileCase(
        id='glm_5_3',
        model_name='THUDM/glm-5.3',
        expected={'json_schema_transformer': InlineDefsJsonSchemaTransformer},
        absent_keys=('zai_supports_reasoning_effort',),
    ),
    ProfileCase(
        id='llama_gguf',
        model_name='bartowski/Llama-3.3-70B-Instruct-GGUF',
        expected={'json_schema_transformer': InlineDefsJsonSchemaTransformer},
    ),
    ProfileCase(
        id='muse_glimmer_gguf',
        model_name='unsloth/Muse-Glimmer-1.5-GGUF',
        expected={
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'may_tokenize_special_tokens_in_content': False,
        },
        absent_keys=('openai_supports_phase',),
    ),
    ProfileCase(
        id='gemma',
        model_name='google/gemma-3-12b-it',
        expected={
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_tool_return_schema': True,
        },
    ),
    ProfileCase(
        id='deepseek',
        model_name='deepseek-ai/DeepSeek-R1',
        expected={'supports_thinking': True, 'thinking_always_enabled': True},
    ),
    ProfileCase(
        id='mistral',
        model_name='mistralai/Mistral-Small-24B',
        expected={'tool_call_id_length': _EXPECTED_MISTRAL_TOOL_CALL_ID_LEN},
    ),
    ProfileCase(
        id='gpt_oss',
        model_name='openai/gpt-oss-20b',
        expected={
            'supports_forced_tool_choice': False,
            'supports_inline_system_prompts': False,
        },
    ),
    ProfileCase(
        id='fallback',
        model_name='custom-unlisted-model',
        expected={'json_schema_transformer': OpenAIJsonSchemaTransformer},
        absent_keys=('tool_call_id_length',),
    ),
)


def _callable_profile(profile: ModelProfile) -> ModelProfile:
    return merge_profile(profile, ModelProfile(supports_tools=True))


def test_public_package_exports_resolve_cleanly() -> None:
    """Verify every package exports an immutable tuple of resolvable public symbols."""
    for module in (pydantic_ai_harness_evals, scenarios_pkg, cli_pkg):
        raw_exports: object = module.__dict__['__all__']
        assert isinstance(raw_exports, tuple)
        exports = _EXPORTS_ADAPTER.validate_python(raw_exports)
        assert exports
        for symbol_name in exports:
            assert not symbol_name.startswith('_')
            assert hasattr(module, symbol_name)


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in _PROFILE_CASES])
def test_resolve_model_profile_normalizes_and_delegates_to_upstream(case: ProfileCase) -> None:
    """Resolve open-weight profiles via `OpenAICompatibleProvider` with safety flags intact."""
    profile = resolve_model_profile(case.model_name)
    if profile is None:
        raise AssertionError(f'expected profile for {case.model_name!r}')
    for key, expected_value in case.expected.items():
        actual_value = profile.get(key)
        if isinstance(expected_value, type):
            assert actual_value is expected_value
        else:
            assert actual_value == expected_value
    for absent_key in case.absent_keys:
        assert absent_key not in profile


def test_inference_endpoint_validates_url_and_model_name() -> None:
    """Reject malformed HTTP(S) `base_url` values, empty `model_name`, and trim whitespace."""
    for bad_url in ('   ', f'127.0.0.1:{_PORT_MLX}/v1', 'http://'):
        with pytest.raises(ValueError, match='`base_url` must be a valid HTTP\\(S\\) URL'):
            InferenceEndpoint(engine='mlx', base_url=bad_url, model_name='Qwen3.5-9B')
    with pytest.raises(ValueError, match='`model_name` must be a non-empty string'):
        InferenceEndpoint(
            engine='mlx',
            base_url=f'http://127.0.0.1:{_PORT_MLX}/v1',
            model_name='',
        )
    trimmed = InferenceEndpoint(
        engine='llama-cpp',
        base_url=f'  http://127.0.0.1:{_PORT_LLAMA}/v1  ',
        model_name='  gemma-4-12b-it  ',
    )
    assert trimmed.base_url == f'http://127.0.0.1:{_PORT_LLAMA}/v1'
    assert trimmed.model_name == 'gemma-4-12b-it'


def test_create_chat_model_supports_all_engines_and_hides_api_key() -> None:
    """Verify `OpenAIChatModel` wiring for all four engines and safe `SecretStr` repr."""
    mlx_endpoint = InferenceEndpoint(
        engine='mlx',
        base_url=f'http://127.0.0.1:{_PORT_MLX}/v1',
        model_name='mlx-community/Qwen3-4B-Instruct-2507-4bit',
        api_key=SecretStr('top-secret'),
    )
    llama_endpoint = InferenceEndpoint(
        engine='llama-cpp',
        base_url=f'http://127.0.0.1:{_PORT_LLAMA}/v1',
        model_name='Qwen3-4B-Instruct-2507',
        api_key='top-secret',
    )
    vllm_endpoint = InferenceEndpoint(
        engine='vllm',
        base_url=f'http://127.0.0.1:{_PORT_VLLM}/v1',
        model_name='Qwen/Qwen3-8B',
        api_key='vllm-local',
    )
    ollama_endpoint = InferenceEndpoint(
        engine='ollama',
        base_url=f'http://127.0.0.1:{_PORT_OLLAMA}/v1',
        model_name='qwen3:4b',
    )

    assert 'top-secret' not in repr(mlx_endpoint)
    assert 'top-secret' not in repr(llama_endpoint)

    mlx_model = create_chat_model(mlx_endpoint)
    llama_model = create_chat_model(llama_endpoint, profile=_callable_profile)
    vllm_model = create_chat_model(vllm_endpoint)
    ollama_model = create_chat_model(ollama_endpoint)

    assert mlx_model.model_name == 'mlx-community/Qwen3-4B-Instruct-2507-4bit'
    assert mlx_model.system == 'mlx'
    assert llama_model.system == 'llama-cpp'
    assert llama_model.profile.get('supports_tools') is True
    assert vllm_model.system == 'vllm'
    assert ollama_model.system == 'ollama'
