"""Manual smoke check for supervisor streaming from .env."""
from __future__ import annotations

import time

from kestrel.config.settings import (
    get_groq_settings,
    get_openrouter_settings,
    get_supervisor_settings,
)
from kestrel.domain.models import ChatMessage
from kestrel.infrastructure.llm.llm_factory import LLMClientFactory


def main() -> None:
    chain = LLMClientFactory.build_supervisor_chain(
        get_supervisor_settings(),
        get_openrouter_settings(),
        get_groq_settings(),
    )
    turns = [ChatMessage(role="user", content="Write three short sentences about falcons")]
    start = time.monotonic()
    first_token_at: float | None = None

    for token in chain.stream_chat("You are a helpful assistant.", turns):
        elapsed = time.monotonic() - start
        if first_token_at is None:
            first_token_at = elapsed
        print(f"[{elapsed:6.3f}s] {token!r}")

    print(f"Time to first token: {first_token_at:.3f}s" if first_token_at is not None else "No tokens")


if __name__ == "__main__":
    main()
