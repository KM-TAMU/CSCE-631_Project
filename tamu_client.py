"""Thin wrapper around the TAMU AI API (OpenAI-compatible gateway) for the double-auction project.

Credentials are read from environment variables (TAMU_API_KEY, CF_COOKIE), or from a .env file.
Every call is a single stateless user message, so a buyer call never sees seller information.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import openai

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional and plain environment variables still work
    def load_dotenv() -> bool:
        return False

TAMU_BASE_URL = "https://chat.tamu.ai/api"
MODEL = os.environ.get("TAMU_MODEL", "protected.Claude-Haiku-4.5")
TEMPERATURE = 1.0
RATE_LIMIT_DELAY_SECONDS = 1.0
MAX_RETRIES = 6

# Thinking-mode models need temperature 1.0 and a large max_tokens. Those would break the short replies used here.
THINKING_MODELS = {
    "protected.Claude Sonnet 4.5",
    "protected.Claude Opus 4.5",
}


@dataclass
class ModelResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int


def build_client() -> openai.OpenAI:
    load_dotenv()
    return openai.OpenAI(
        base_url=TAMU_BASE_URL,
        api_key=os.environ["TAMU_API_KEY"],
        default_headers={"Cookie": os.environ["CF_COOKIE"]},
    )


def call_model(
    client: openai.OpenAI,
    prompt: str,
    model: str = MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = 600,
) -> ModelResponse:
    """Make one chat-completion call and return the assembled text.

    Streaming is required by the TAMU gateway (non-streaming responses are
    string-wrapped and break the OpenAI client's parser).
    """
    if model in THINKING_MODELS:
        raise ValueError(f"{model} is a thinking-mode model (needs max_tokens>=16384); use a Haiku model for this project")

    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            text = ""
            prompt_tokens = 0
            completion_tokens = 0
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    text += chunk.choices[0].delta.content
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tokens = getattr(usage, "prompt_tokens", prompt_tokens)
                    completion_tokens = getattr(usage, "completion_tokens", completion_tokens)
            if not text and not completion_tokens:
                raise RuntimeError(
                    "The TAMU gateway returned no content; CF_COOKIE has probably expired, so refresh it from chat.tamu.ai"
                )
            time.sleep(RATE_LIMIT_DELAY_SECONDS)
            return ModelResponse(text=text, model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        except (openai.APIConnectionError, openai.RateLimitError, openai.APITimeoutError) as exc:
            last_error = exc
            time.sleep(RATE_LIMIT_DELAY_SECONDS * (attempt + 1))
        except openai.BadRequestError as exc:
            # The gateway occasionally returns a transient 400 "Server Connection Error".
            # Retry those, but fail fast on any other 400 so real request bugs do not loop silently.
            if "Server Connection Error" not in str(exc):
                raise
            last_error = exc
            time.sleep(RATE_LIMIT_DELAY_SECONDS * (attempt + 1))

    raise RuntimeError(f"call_model failed after {MAX_RETRIES} attempts") from last_error


class TamuModelClient:
    """Adapter with the interface auction_eval.py expects: .model and .complete(prompt, max_tokens, nonce).

    The nonce only separates cache entries in auction_eval.py; it is never sent to the model.
    """

    def __init__(self, model: str = MODEL):
        self.model = model
        self._client = build_client()

    def complete(self, prompt: str, max_tokens: int, nonce: str) -> tuple[str, int, int]:
        r = call_model(self._client, prompt, model=self.model, max_tokens=max_tokens)
        return r.text, r.prompt_tokens, r.completion_tokens
