"""Generation-provider boundary, deterministic fixtures, and live adapter."""

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from typing import Any, Protocol, cast, runtime_checkable

from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import ConfigDict, Field, ValidationError, model_validator

from agentic_eval_toyapp.diagnostics import CompletionDiagnostics, log_provider_failure
from agentic_eval_toyapp.models import (
    SEARCH_TOOL_NAME,
    AgentAction,
    AgentActionKind,
    AnswerAction,
    ApiModel,
    ClarifyAction,
    ModelRequest,
    NonEmptyString,
    SearchAction,
)
from agentic_eval_toyapp.structured_models import NullableOmittedAsNone


class GenerationProviderError(RuntimeError):
    """Raised when a generation provider cannot produce a valid action."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        completion: CompletionDiagnostics | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.completion = completion


class InvalidGenerationActionError(GenerationProviderError):
    """Raised when a provider response can be retried with schema feedback."""


@dataclass(frozen=True, slots=True)
class StructuredCompletion:
    """Model text plus optional safe metadata from the provider response."""

    content: str
    diagnostics: CompletionDiagnostics


@dataclass(frozen=True, slots=True)
class ToolCallCompletion:
    """The single tool call a model made, plus safe response metadata."""

    name: str
    arguments: str
    diagnostics: CompletionDiagnostics


def unpack_completion(
    value: str | StructuredCompletion,
) -> tuple[str, CompletionDiagnostics | None]:
    """Support deterministic string fakes and metadata-bearing live responses."""
    if isinstance(value, StructuredCompletion):
        return value.content, value.diagnostics
    return value, None


def _langfuse_openai_client_class() -> Any:
    """Load the globally instrumenting Langfuse wrapper only when requested."""
    langfuse_openai_module = cast(Any, import_module("langfuse.openai"))
    return langfuse_openai_module.AsyncOpenAI


@runtime_checkable
class GenerationProvider(Protocol):
    """Narrow interface for selecting one validated agent action."""

    @property
    def model_id(self) -> str:
        """Return the generation model or fixture identifier."""
        ...

    @property
    def revision(self) -> str:
        """Return the generation model or fixture revision."""
        ...

    async def generate_action(self, request: ModelRequest) -> AgentAction:
        """Return exactly one validated action for the current context."""
        ...


class StructuredCompletionClient(Protocol):
    """Transport boundary for one OpenAI-compatible structured completion."""

    async def create(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str | StructuredCompletion:
        """Return text, optionally with provider-reported completion metadata.

        ``observation_name`` names the Langfuse generation when the client is
        instrumented, so each agent's calls keep a stable, familiar name.
        """
        ...


class ToolCallingCompletionClient(StructuredCompletionClient, Protocol):
    """Structured-completion transport that can also offer function tools."""

    async def create_with_tools(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> ToolCallCompletion:
        """Require the model to call exactly one of the offered tools."""
        ...


class ToolOrReplyCompletionClient(StructuredCompletionClient, Protocol):
    """Transport that lets the model either call a tool or give a structured reply."""

    async def create_tool_or_reply(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str | StructuredCompletion | ToolCallCompletion:
        """Return the single tool call the model made, or else its structured reply."""
        ...


class ImageCompletionClient(Protocol):
    """Transport for one completion whose user message carries an image."""

    async def create_from_image(
        self,
        *,
        model: str,
        system_prompt: str,
        instruction: str,
        image_data_url: str,
        response_schema: dict[str, Any] | None,
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion:
        """Send one image with a text instruction and return the model's reply.

        Without ``response_schema`` the request asks for plain text.
        """
        ...


class ChatCompletionClient(
    ToolCallingCompletionClient,
    ToolOrReplyCompletionClient,
    ImageCompletionClient,
    Protocol,
):
    """Transport offering every call shape the agents and the transcriber use."""


def _structured_content(response: Any, diagnostics: CompletionDiagnostics) -> str:
    """Return the first choice's non-blank content, or raise a provider failure."""
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise GenerationProviderError(
            "live model returned no structured content",
            code="empty_content",
            completion=diagnostics,
        )
    return content


def _single_tool_call(
    tool_calls: Any, diagnostics: CompletionDiagnostics
) -> ToolCallCompletion:
    """Return the one well-formed tool call, or raise a repairable error."""
    # A missing or extra tool call is a recoverable model mistake, so it
    # raises the repairable error rather than a provider failure.
    if len(tool_calls) != 1:
        raise InvalidGenerationActionError(
            "live model did not return exactly one tool call",
            code="missing_tool_call" if not tool_calls else "multiple_tool_calls",
            completion=diagnostics,
        )
    function: Any = getattr(tool_calls[0], "function", None)
    name: object = getattr(function, "name", None)
    arguments: object = getattr(function, "arguments", None)
    if not isinstance(name, str) or not isinstance(arguments, str):
        raise InvalidGenerationActionError(
            "live model returned a malformed tool call",
            code="invalid_tool_call",
            completion=diagnostics,
        )
    return ToolCallCompletion(name=name, arguments=arguments, diagnostics=diagnostics)


def _response_format(
    response_schema: dict[str, Any], *, name: str = "agent_action"
) -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": response_schema,
            "strict": True,
        },
    }


class OpenAICompatibleChatClient:
    """Small asynchronous client for an OpenAI-wire-compatible endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        instrument_with_langfuse: bool = False,
        langfuse_public_key: str | None = None,
        http_client: DefaultAsyncHttpxClient | None = None,
    ) -> None:
        client_class: Any = (
            _langfuse_openai_client_class() if instrument_with_langfuse else AsyncOpenAI
        )
        self._instrument_with_langfuse = instrument_with_langfuse
        self._langfuse_public_key = langfuse_public_key
        client_arguments: dict[str, object] = {}
        if http_client is not None:
            client_arguments["http_client"] = http_client
        self._client: Any = client_class(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            max_retries=0,
            **client_arguments,
        )

    def _tracing_arguments(
        self, observation_name: str, *, operation: str
    ) -> dict[str, object]:
        """Return the drop-in's extra arguments, or none when it is off.

        The public key is passed explicitly because the drop-in's client lookup
        returns a disabled client when the process knows several projects.
        """
        if not self._instrument_with_langfuse:
            return {}
        arguments: dict[str, object] = {
            "name": observation_name,
            "metadata": {"operation": operation},
        }
        if self._langfuse_public_key is not None:
            arguments["langfuse_public_key"] = self._langfuse_public_key
        return arguments

    async def create(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion:
        """Request one strict JSON-schema response and retain safe metadata."""
        response: Any = await self._client.chat.completions.create(
            model=model,
            messages=list(messages),
            response_format=_response_format(response_schema),
            temperature=temperature,
            max_tokens=max_tokens,
            **self._tracing_arguments(
                observation_name, operation="structured_action_selection"
            ),
        )
        diagnostics = CompletionDiagnostics.from_response(response)
        if not response.choices:
            raise GenerationProviderError(
                "live model returned no choices",
                code="empty_choices",
                completion=diagnostics,
            )
        content = _structured_content(response, diagnostics)
        return StructuredCompletion(content=content, diagnostics=diagnostics)

    async def create_with_tools(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> ToolCallCompletion:
        """Require exactly one tool call and return its name and arguments."""
        response: Any = await self._client.chat.completions.create(
            model=model,
            messages=list(messages),
            tools=list(tools),
            tool_choice="required",
            parallel_tool_calls=False,
            temperature=temperature,
            max_tokens=max_tokens,
            **self._tracing_arguments(observation_name, operation="tool_selection"),
        )
        diagnostics = CompletionDiagnostics.from_response(response)
        if not response.choices:
            raise GenerationProviderError(
                "live model returned no choices",
                code="empty_choices",
                completion=diagnostics,
            )
        tool_calls: Any = response.choices[0].message.tool_calls or ()
        return _single_tool_call(tool_calls, diagnostics)

    async def create_tool_or_reply(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion | ToolCallCompletion:
        """Offer tools and a reply schema together, and return what the model chose."""
        response: Any = await self._client.chat.completions.create(
            model=model,
            messages=list(messages),
            tools=list(tools),
            tool_choice="auto",
            parallel_tool_calls=False,
            response_format=_response_format(response_schema),
            temperature=temperature,
            max_tokens=max_tokens,
            **self._tracing_arguments(
                observation_name, operation="tool_or_reply_selection"
            ),
        )
        diagnostics = CompletionDiagnostics.from_response(response)
        if not response.choices:
            raise GenerationProviderError(
                "live model returned no choices",
                code="empty_choices",
                completion=diagnostics,
            )
        # A tool call wins over any content sent alongside it, because content
        # next to a tool call can only be stray text, not a second action.
        tool_calls: Any = response.choices[0].message.tool_calls or ()
        if tool_calls:
            return _single_tool_call(tool_calls, diagnostics)
        content = _structured_content(response, diagnostics)
        return StructuredCompletion(content=content, diagnostics=diagnostics)

    async def create_from_image(
        self,
        *,
        model: str,
        system_prompt: str,
        instruction: str,
        image_data_url: str,
        response_schema: dict[str, Any] | None,
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion:
        """Send a text part and a high-detail image part in one user message."""
        # High detail makes the model read small print, such as the dates and
        # amounts on a receipt, instead of a downscaled thumbnail.
        user_content: list[dict[str, object]] = [
            {"type": "text", "text": instruction},
            {
                "type": "image_url",
                "image_url": {"url": image_data_url, "detail": "high"},
            },
        ]
        format_arguments: dict[str, object] = (
            {}
            if response_schema is None
            else {
                "response_format": _response_format(
                    response_schema, name="transcription"
                )
            }
        )
        response: Any = await self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **format_arguments,
            **self._tracing_arguments(
                observation_name, operation="image_transcription"
            ),
        )
        diagnostics = CompletionDiagnostics.from_response(response)
        if not response.choices:
            raise GenerationProviderError(
                "live model returned no choices",
                code="empty_choices",
                completion=diagnostics,
            )
        content = _structured_content(response, diagnostics)
        return StructuredCompletion(content=content, diagnostics=diagnostics)


class _StructuredAgentReply(NullableOmittedAsNone):
    """Gateway-friendly flat representation of an answer or a clarifying question.

    Search is not part of this schema, because the model searches by calling the
    ``search_knowledge_base`` tool. Only a reply that ends the turn arrives as
    structured content.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: AgentActionKind
    question: NonEmptyString | None
    markdown: NonEmptyString | None
    citations: tuple[NonEmptyString, ...]

    @model_validator(mode="after")
    def validate_reply_fields(self) -> "_StructuredAgentReply":
        """Require exactly the fields that belong to the selected reply."""
        if self.kind is AgentActionKind.SEARCH:
            raise ValueError("search is a tool call, not a structured reply")
        if self.kind is AgentActionKind.CLARIFY:
            if self.question is None or self.markdown is not None:
                raise ValueError("clarify requires only question")
            if self.citations:
                raise ValueError("clarify cannot declare citations")
        elif self.markdown is None or self.question is not None:
            raise ValueError("answer requires only markdown and citations")
        return self

    def to_domain_action(self) -> ClarifyAction | AnswerAction:
        """Convert the transport schema into the existing domain union."""
        if self.kind is AgentActionKind.CLARIFY:
            if self.question is None:  # Defensive; validated above.
                raise AssertionError("validated clarification is unavailable")
            return ClarifyAction(question=self.question)
        if self.markdown is None:  # Defensive; validated above.
            raise AssertionError("validated answer Markdown is unavailable")
        return AnswerAction(markdown=self.markdown, citations=self.citations)


class _SearchToolArguments(ApiModel):
    """Search the policy knowledge base with one focused query."""

    query: NonEmptyString = Field(description="One focused search query.")
    top_k: int = Field(
        ge=1, le=8, description="How many chunks to return, from 1 to 8."
    )


def make_object_schemas_strict(node: object) -> None:
    """Require every declared property in nested JSON-schema objects."""
    if isinstance(node, dict):
        mapping = cast(dict[str, object], node)
        properties = mapping.get("properties")
        if isinstance(properties, dict):
            typed_properties = cast(dict[str, object], properties)
            mapping["additionalProperties"] = False
            mapping["required"] = list(typed_properties)
        for value in mapping.values():
            make_object_schemas_strict(value)
    elif isinstance(node, list):
        for value in cast(list[object], node):
            make_object_schemas_strict(value)


def search_tool() -> dict[str, Any]:
    """Build the strict function tool that offers knowledge-base search."""
    parameters = _SearchToolArguments.model_json_schema()
    description = str(parameters.pop("description", "")).strip()
    parameters.pop("title", None)
    for field_schema in cast(dict[str, Any], parameters["properties"]).values():
        cast(dict[str, Any], field_schema).pop("title", None)
    make_object_schemas_strict(parameters)
    return {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL_NAME,
            "description": description,
            "parameters": parameters,
            "strict": True,
        },
    }


def _agent_reply_schema() -> dict[str, Any]:
    schema = _StructuredAgentReply.model_json_schema()
    make_object_schemas_strict(schema)
    return schema


class OpenAIChatGenerationProvider:
    """Select validated agent actions through an OpenAI-compatible model."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        revision: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        instrument_with_langfuse: bool = False,
        client: ToolOrReplyCompletionClient | None = None,
    ) -> None:
        if not api_key.strip() or not base_url.strip():
            raise ValueError("api_key and base_url must not be blank")
        if not model.strip() or not revision.strip():
            raise ValueError("model and revision must not be blank")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._model_id = model.strip()
        self._revision = revision.strip()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client: ToolOrReplyCompletionClient = (
            client
            or OpenAICompatibleChatClient(
                api_key=api_key.strip(),
                base_url=base_url.strip(),
                timeout_seconds=timeout_seconds,
                instrument_with_langfuse=instrument_with_langfuse,
            )
        )
        self._reply_schema = _agent_reply_schema()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    async def generate_action(self, request: ModelRequest) -> AgentAction:
        """Ask the model for one action and validate what it chose.

        Search is offered as a tool, and only on calls where it is available, so
        the recorded generation shows exactly the options the model had. Answers
        and clarifying questions end the turn, so they are structured replies.
        """
        search_offered = AgentActionKind.SEARCH in request.available_actions
        reply_kinds = tuple(
            action
            for action in request.available_actions
            if action is not AgentActionKind.SEARCH
        )
        context = {
            "task": "Choose exactly one next action for the current agent turn.",
            "action_feedback": request.action_feedback,
            "user_message": request.user_message,
            "conversation_history": [
                message.model_dump(mode="json") for message in request.history
            ],
            "retrieval": {
                "attempted": request.retrieval_attempted,
                "remaining_searches": request.remaining_searches,
                "default_top_k": request.default_top_k,
                "maximum_top_k": 8,
                "allowed_citation_ids": [
                    chunk.chunk_id for chunk in request.retrieved_chunks
                ],
                "chunks": [
                    chunk.model_dump(mode="json") for chunk in request.retrieved_chunks
                ],
            },
            "model_call_number": request.model_call_number,
        }
        messages = (
            {"role": "system", "content": request.system_prompt},
            {
                "role": "user",
                "content": json.dumps(context, ensure_ascii=False),
            },
        )
        started_at = perf_counter()
        try:
            completion = await self._complete(
                messages, search_offered=search_offered, reply_kinds=reply_kinds
            )
        except GenerationProviderError as error:
            log_provider_failure(
                agent="rag",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
                code=error.code,
                completion=error.completion,
            )
            raise
        except Exception as error:
            log_provider_failure(
                agent="rag",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
            )
            raise GenerationProviderError("live model request failed") from error
        if isinstance(completion, ToolCallCompletion):
            return self._search_action(
                completion,
                search_offered=search_offered,
                request=request,
                started_at=started_at,
            )
        content, diagnostics = unpack_completion(completion)
        try:
            reply = _StructuredAgentReply.model_validate_json(content)
        except ValidationError as error:
            raise self._invalid_action(
                "live model returned an invalid structured action",
                code="invalid_schema",
                request=request,
                started_at=started_at,
                completion=diagnostics,
                cause=error,
            ) from error
        if reply.kind not in reply_kinds:
            raise self._invalid_action(
                "live model returned an unavailable structured action",
                code="unavailable_action",
                request=request,
                started_at=started_at,
                completion=diagnostics,
            )
        return reply.to_domain_action()

    async def _complete(
        self,
        messages: tuple[dict[str, str], ...],
        *,
        search_offered: bool,
        reply_kinds: tuple[AgentActionKind, ...],
    ) -> str | StructuredCompletion | ToolCallCompletion:
        """Send the call shape that matches the actions offered on this call.

        ``ModelRequest`` guarantees at least one reply kind, so the model can
        always end the turn.
        """
        response_schema = deepcopy(self._reply_schema)
        definitions = cast(dict[str, Any], response_schema["$defs"])
        action_kind = cast(dict[str, Any], definitions["AgentActionKind"])
        action_kind["enum"] = [action.value for action in reply_kinds]
        if not search_offered:
            return await self._client.create(
                model=self._model_id,
                messages=messages,
                response_schema=response_schema,
                observation_name="model-action",
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        return await self._client.create_tool_or_reply(
            model=self._model_id,
            messages=messages,
            tools=(search_tool(),),
            response_schema=response_schema,
            observation_name="model-action",
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

    def _search_action(
        self,
        completion: ToolCallCompletion,
        *,
        search_offered: bool,
        request: ModelRequest,
        started_at: float,
    ) -> SearchAction:
        """Validate the search tool call in the app, as the coordinator does."""
        if not search_offered or completion.name != SEARCH_TOOL_NAME:
            raise self._invalid_action(
                "live model called a tool that was not offered",
                code="unavailable_action",
                request=request,
                started_at=started_at,
                completion=completion.diagnostics,
            )
        try:
            arguments = _SearchToolArguments.model_validate_json(completion.arguments)
        except ValidationError as error:
            raise self._invalid_action(
                "live model returned invalid search tool arguments",
                code="invalid_schema",
                request=request,
                started_at=started_at,
                completion=completion.diagnostics,
                cause=error,
            ) from error
        return SearchAction(query=arguments.query, top_k=arguments.top_k)

    def _invalid_action(
        self,
        message: str,
        *,
        code: str,
        request: ModelRequest,
        started_at: float,
        completion: CompletionDiagnostics | None,
        cause: Exception | None = None,
    ) -> InvalidGenerationActionError:
        """Log a repairable model mistake and return the error to raise."""
        error = InvalidGenerationActionError(message, code=code, completion=completion)
        log_provider_failure(
            agent="rag",
            model=self._model_id,
            attempt=request.model_call_number,
            max_tokens=self._max_tokens,
            started_at=started_at,
            error=cause or error,
            code=code,
            completion=completion,
        )
        return error


class ScriptedGenerationProvider:
    """Return a fixed action sequence for deterministic offline tests."""

    def __init__(
        self,
        actions: Sequence[AgentAction],
        *,
        model_id: str = "scripted-generation-fixture",
        revision: str = "v1",
    ) -> None:
        if not actions:
            raise ValueError("at least one scripted action is required")
        if not model_id.strip() or not revision.strip():
            raise ValueError("model_id and revision must not be blank")
        self._actions = tuple(actions)
        self._model_id = model_id.strip()
        self._revision = revision.strip()
        self._position = 0
        self._requests: list[ModelRequest] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def requests(self) -> tuple[ModelRequest, ...]:
        """Return immutable request history for test assertions."""
        return tuple(self._requests)

    @property
    def actions_remaining(self) -> int:
        """Return the number of scripted actions not yet consumed."""
        return len(self._actions) - self._position

    async def generate_action(self, request: ModelRequest) -> AgentAction:
        self._requests.append(request)
        if self._position >= len(self._actions):
            raise GenerationProviderError("scripted action sequence is exhausted")
        action = self._actions[self._position]
        self._position += 1
        return action


class ExtractiveGenerationProvider:
    """Build deterministic search and cited extractive-answer actions."""

    @property
    def model_id(self) -> str:
        return "deterministic-extractive-provider"

    @property
    def revision(self) -> str:
        return "v1"

    async def generate_action(self, request: ModelRequest) -> AgentAction:
        """Search once, then quote all retrieved chunks with exact citations."""
        if not request.retrieved_chunks:
            if request.retrieval_attempted:
                return AnswerAction(
                    markdown="No relevant evidence was found in the knowledge base.",
                    citations=(),
                )
            if request.remaining_searches < 1:
                raise GenerationProviderError("no search action remains")
            return SearchAction(
                query=request.user_message,
                top_k=request.default_top_k,
            )

        citations = tuple(chunk.chunk_id for chunk in request.retrieved_chunks)
        sections = tuple(
            f"### {chunk.title}\n\n{chunk.text} [{chunk.chunk_id}]"
            for chunk in request.retrieved_chunks
        )
        return AnswerAction(
            markdown="## Retrieved policy information\n\n" + "\n\n".join(sections),
            citations=citations,
        )
