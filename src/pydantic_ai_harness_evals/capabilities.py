"""Reusable harness capabilities for tool schema compatibility and retry recovery."""

from __future__ import annotations as _annotations

from dataclasses import KW_ONLY, dataclass, replace
from typing import ClassVar, Never

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ToolFailed, ToolRetriesExceeded
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import (
    AgentDepsT,
    ToolDefinition,
    ToolSelector,
    matches_tool_selector,
)

__all__ = (
    'EXHAUSTED_RETRY_LAST_CAUSE_ATTR',
    'EXHAUSTED_RETRY_MAX_RETRIES_ATTR',
    'ReportExhaustedRetries',
    'SetToolStrict',
)

EXHAUSTED_RETRY_LAST_CAUSE_ATTR = 'harness_evals.report_exhausted_retries.last_cause'
"""Span attribute recording the retry cause when `ToolRetriesExceeded` becomes `ToolFailed`."""
EXHAUSTED_RETRY_MAX_RETRIES_ATTR = 'harness_evals.report_exhausted_retries.max_retries'
"""Span attribute recording the exhausted retry limit on the `execute_tool` span."""


@dataclass
class ReportExhaustedRetries(AbstractCapability[AgentDepsT]):
    """Convert exhausted tool retries into recoverable `ToolFailed` results.

    When a tool exhausts its retry budget during execution, `pydantic-ai` aborts
    the run with [`ToolRetriesExceeded`][pydantic_ai.exceptions.ToolRetriesExceeded].
    Raising [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] instead hands the
    failure back to the model so it can inspect workspace state and choose a
    different strategy. Bound repeated recovery attempts with
    [`UsageLimits`][pydantic_ai.usage.UsageLimits].

    No default class `id` is declared, so multiple instances with distinct `tools`
    selectors compose cleanly through
    [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability].

    When a retry-exhaustion error is converted, the active `execute_tool` span
    is annotated with `harness_evals.report_exhausted_retries.max_retries` and
    `harness_evals.report_exhausted_retries.last_cause`. Exception messages are
    never copied into span attributes outside the run's content policy.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness_evals import (
        InferenceEndpoint,
        ReportExhaustedRetries,
        create_chat_model,
    )

    model = create_chat_model(
        InferenceEndpoint(
            engine='llama-cpp',
            base_url='http://127.0.0.1:8082/v1',
            model_name='Qwen3.5-9B-Instruct',
        )
    )
    agent = Agent(model, capabilities=[ReportExhaustedRetries()])
    ```
    """

    telemetry_namespace: ClassVar[str | None] = 'harness_evals.report_exhausted_retries'
    """Namespace stamped on capability spans and prefixing custom tool-call attributes."""

    _: KW_ONLY
    tools: ToolSelector[AgentDepsT] = 'all'
    """Tools whose exhausted [`ModelRetry`][pydantic_ai.ModelRetry] errors become
    [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] results.
    """

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the declarative agent spec identifier for this capability."""
        return 'ReportExhaustedRetries'

    @classmethod
    def from_spec(
        cls,
        tools: ToolSelector[AgentDepsT] = 'all',
    ) -> ReportExhaustedRetries[AgentDepsT]:
        """Create from a declarative spec.

        Accepts `tools` positionally so short spec forms load alongside keyword forms:

        - Short: `{ReportExhaustedRetries: [edit_file]}`
        - Keyword: `{ReportExhaustedRetries: {tools: [edit_file]}}`
        """
        return cls(tools=tools)

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Never:
        """Convert retry-exhaustion `ToolRetriesExceeded` errors into `ToolFailed`.

        Args:
            ctx: Active run context for the failing tool call.
            call: Tool call part that raised during execution.
            tool_def: Definition of the failing tool.
            args: Validated tool arguments (unused).
            error: Exception raised by tool execution.

        Raises:
            ToolFailed: When `error` is a `ToolRetriesExceeded` caused by `ModelRetry`
                for a tool matching `self.tools`.
            Exception: Re-raises `error` unchanged for all other cases.
        """
        del args
        try:
            cause = error.__cause__
            if not isinstance(error, ToolRetriesExceeded) or not isinstance(cause, ModelRetry):
                raise error
            if not await matches_tool_selector(self.tools, ctx, tool_def):
                raise error
            ctx.instrumentation.annotate_tool_call(
                {
                    EXHAUSTED_RETRY_MAX_RETRIES_ATTR: error.max_retries,
                    EXHAUSTED_RETRY_LAST_CAUSE_ATTR: error.last_cause,
                }
            )
            raise ToolFailed(
                f'{cause.message}\n\n`{call.tool_name}` exhausted its retry limit '
                f'({error.max_retries}). Inspect the current workspace state and try a '
                'different approach.'
            ) from error
        finally:
            # Raised exception tracebacks retain this frame; clear references to release `ctx.deps`.
            del ctx, error


@dataclass
class SetToolStrict(AbstractCapability[AgentDepsT]):
    """Set `strict` on selected tools that leave `strict` unset.

    Inference backends and client profiles can otherwise infer strict schema
    mode (`strict=True`), causing unsupported schema rejections or bypassing
    argument-repair hooks on local and self-hosted inference servers.

    Only function tools are updated by default (`include_output_tools=False`),
    matching `Coder`, because output tools run output validation hooks rather
    than `before_tool_validate` hooks such as `RepairToolArguments`. Enable
    `include_output_tools=True` only when a backend explicitly requires relaxing
    output-tool schemas.

    No default class `id` is declared, so multiple instances with distinct `tools`
    selectors compose cleanly through
    [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability].

    This capability emits no custom telemetry spans because tool-definition
    preparation is declarative per-step configuration.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness_evals import InferenceEndpoint, SetToolStrict, create_chat_model

    model = create_chat_model(
        InferenceEndpoint(
            engine='llama-cpp',
            base_url='http://127.0.0.1:8082/v1',
            model_name='Qwen3.5-9B-Instruct',
        )
    )
    agent = Agent(model, capabilities=[SetToolStrict(strict=False)])
    ```
    """

    strict: bool = False
    """Value assigned to [`ToolDefinition.strict`][pydantic_ai.tools.ToolDefinition.strict]
    when it is currently `None`.
    """

    _: KW_ONLY
    tools: ToolSelector[AgentDepsT] = 'all'
    """Selector controlling which tool definitions are updated."""

    include_output_tools: bool = False
    """Whether matching output tools are updated alongside function tools."""

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the declarative agent spec identifier for this capability."""
        return 'SetToolStrict'

    @classmethod
    def from_spec(
        cls,
        strict: bool = False,
        *,
        tools: ToolSelector[AgentDepsT] = 'all',
        include_output_tools: bool = False,
    ) -> SetToolStrict[AgentDepsT]:
        """Create from a declarative spec.

        Supports both short and keyword forms in YAML/JSON specs:

        - Short: `{SetToolStrict: false}`
        - Keyword: `{SetToolStrict: {strict: false, tools: [edit_file]}}`
        """
        return cls(strict=strict, tools=tools, include_output_tools=include_output_tools)

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Apply `strict` to matching function tools when `strict` is unset.

        Implemented via `prepare_tools` and `prepare_output_tools` rather than
        `PreparedToolset` because `get_wrapper_toolset` wraps only function
        toolsets and never reaches output tools.
        """
        return await self._apply_strict(ctx, tool_defs)

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Apply `strict` to matching output tools when explicitly enabled."""
        if not self.include_output_tools:
            return tool_defs
        return await self._apply_strict(ctx, tool_defs)

    async def _apply_strict(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Apply `self.strict` to matching tools whose `strict` is currently `None`."""
        resolved: list[ToolDefinition] = []
        for tool_def in tool_defs:
            if tool_def.strict is None and await matches_tool_selector(self.tools, ctx, tool_def):
                resolved.append(replace(tool_def, strict=self.strict))
            else:
                resolved.append(tool_def)
        return resolved
