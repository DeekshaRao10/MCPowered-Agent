"""Sarvam AI Chat Completions client via the OpenAI-compatible SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, RateLimitError

from mcpowered_agent.config.settings import Settings
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIClientError(RuntimeError):
    """Raised when the Sarvam API returns an error or invalid response."""


@dataclass(slots=True)
class LLMToolCall:
    """Normalized function tool call requested by the LLM."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass(slots=True)
class LLMResponse:
    """Normalized output from a Sarvam Chat Completions API call."""

    response_id: str
    text: str
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    raw_output: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    usage: dict[str, Any] | None = None


def _parse_tool_arguments(raw_arguments: str) -> tuple[dict[str, Any], str | None]:
    """Parse JSON arguments emitted by the LLM without raising on malformed JSON."""
    if not raw_arguments or not raw_arguments.strip():
        return {}, None
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return {}, f"Malformed JSON arguments: {exc}"

    if not isinstance(parsed, dict):
        return {}, "Tool arguments must decode to a JSON object."
    return parsed, None


class OpenAIClient:
    """Async client calling Sarvam AI's Chat Completions API with tool support."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else (settings.sarvam_api_key if settings else "")
        resolved_model = (
            model if model is not None else (settings.sarvam_model if settings else "sarvam-105b")
        )
        resolved_base_url = (
            base_url
            if base_url is not None
            else (settings.sarvam_base_url if settings else "https://api.sarvam.ai/v1")
        )

        if client is None and not resolved_key:
            raise OpenAIClientError(
                "SARVAM_API_KEY is not configured. Set it in your environment or .env file."
            )

        self.model = resolved_model
        self.base_url = resolved_base_url
        self._client = client or AsyncOpenAI(
            api_key=resolved_key,
            base_url=resolved_base_url,
            default_headers={"api-subscription-key": resolved_key},
        )

    def format_tool_result_item(self, call_id: str, output: str) -> dict[str, Any]:
        """Format a tool execution result message for Chat Completions."""
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": output,
        }

    async def generate_response(
        self,
        input_items: list[dict[str, Any]],
        *,
        instructions: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = 0.2,
    ) -> LLMResponse:
        """Call Sarvam's Chat Completions API and normalize text + tool calls."""
        messages: list[dict[str, Any]] = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        messages.extend(input_items)

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = tool_choice

        try:
            response = await self._client.chat.completions.create(**request_kwargs)
        except RateLimitError as exc:
            logger.error("Sarvam rate limit exceeded: %s", exc)
            raise OpenAIClientError(f"Sarvam rate limit exceeded: {exc}") from exc
        except (APIConnectionError, APITimeoutError) as exc:
            logger.error("Sarvam network error: %s", exc)
            raise OpenAIClientError(f"Sarvam connection error: {exc}") from exc
        except APIError as exc:
            logger.error("Sarvam API error: %s", exc)
            raise OpenAIClientError(f"Sarvam API error: {exc}") from exc
        except Exception as exc:
            logger.error("Unexpected Sarvam client error: %s", exc)
            raise OpenAIClientError(f"Unexpected Sarvam error: {exc}") from exc

        return self._parse_response(response)

    def _parse_response(self, response: Any) -> LLMResponse:
        """Extract text, tool calls, and replayable assistant message from ChatCompletion."""
        choices = getattr(response, "choices", None) or []
        if not choices:
            return LLMResponse(
                response_id=str(getattr(response, "id", "")),
                text="",
                model=str(getattr(response, "model", self.model)),
            )

        message = getattr(choices[0], "message", None)
        content = (getattr(message, "content", None) or "") if message is not None else ""
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )

        raw_tool_calls = (getattr(message, "tool_calls", None) or []) if message is not None else []
        tool_calls: list[LLMToolCall] = []
        replay_tool_calls: list[dict[str, Any]] = []

        for tc in raw_tool_calls:
            tc_id = getattr(tc, "id", None) or (tc.get("id") if isinstance(tc, dict) else "")
            fn = getattr(tc, "function", None) or (tc.get("function") if isinstance(tc, dict) else None)
            fn_name = getattr(fn, "name", None) or (fn.get("name") if isinstance(fn, dict) else "")
            fn_args = getattr(fn, "arguments", None)
            if fn_args is None and isinstance(fn, dict):
                fn_args = fn.get("arguments", "{}")
            raw_args_str = fn_args if isinstance(fn_args, str) else json.dumps(fn_args or {})
            parsed_args, parse_error = _parse_tool_arguments(raw_args_str)

            tool_calls.append(
                LLMToolCall(
                    call_id=str(tc_id),
                    name=str(fn_name),
                    arguments=parsed_args,
                    raw_arguments=raw_args_str,
                    parse_error=parse_error,
                )
            )
            replay_tool_calls.append(
                {
                    "id": str(tc_id),
                    "type": "function",
                    "function": {
                        "name": str(fn_name),
                        "arguments": raw_args_str,
                    },
                }
            )

        raw_output: list[dict[str, Any]] = []
        if replay_tool_calls:
            raw_output.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": replay_tool_calls,
                }
            )
        elif content:
            raw_output.append({"role": "assistant", "content": content})

        usage_obj = getattr(response, "usage", None)
        usage_dict = (
            usage_obj.model_dump()
            if hasattr(usage_obj, "model_dump")
            else (usage_obj if isinstance(usage_obj, dict) else None)
        )

        return LLMResponse(
            response_id=str(getattr(response, "id", "")),
            text=str(content).strip(),
            tool_calls=tool_calls,
            raw_output=raw_output,
            model=str(getattr(response, "model", self.model)),
            usage=usage_dict,
        )


SarvamClient = OpenAIClient
