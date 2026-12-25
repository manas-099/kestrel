"""Factory for constructing the supervisor LLMChain from settings.

Callers depend on this factory and the LLMPort interface - never on
OpenRouterClient / GroqFallbackClient directly. Backends without an API key
are left out of the chain; a chain with no available backend raises ConfigError.
"""

from __future__ import annotations

import logging

from kestrel.config.settings import (
    GroqSettings,
    OpenRouterSettings,
    SupervisorSettings,
)
from kestrel.domain.exceptions import ConfigError
from kestrel.domain.ports import LLMPort
from kestrel.infrastructure.llm.chain import LLMChain
from kestrel.infrastructure.llm.groq_client import GroqFallbackClient
from kestrel.infrastructure.llm.openrouter_client import OpenRouterClient

logger = logging.getLogger("kestrel.llm.factory")


class LLMClientFactory:
    @staticmethod
    def build_supervisor_chain(
        chain_settings: SupervisorSettings,
        openrouter_settings: OpenRouterSettings,
        groq_settings: GroqSettings,
    ) -> LLMChain:
        backends: dict[str, LLMPort] = {}
        supports_structured: dict[str, bool] = {}

        if openrouter_settings.API_KEY.strip():
            backends["openrouter"] = OpenRouterClient(openrouter_settings)
            supports_structured["openrouter"] = openrouter_settings.SUPPORTS_STRUCTURED_OUTPUT
        if groq_settings.API_KEY.strip():
            backends["groq"] = GroqFallbackClient(groq_settings)
            supports_structured["groq"] = True

        requested = chain_settings.chain_order
        order = [name for name in requested if name in backends]
        skipped = [name for name in requested if name not in backends]
        if skipped:
            logger.warning(
                "SUPERVISOR_CHAIN names unavailable backend(s) %s (missing API key or unknown) - skipped",
                skipped,
            )
        if not order:
            raise ConfigError(
                "No LLM backend available for the supervisor. Set OPENROUTER_API_KEY "
                f"and/or GROQ_API_KEY in .env (SUPERVISOR_CHAIN={chain_settings.CHAIN})."
            )

        logger.info("supervisor chain order=%s", order)
        return LLMChain(
            role="supervisor",
            order=order,
            backends=backends,
            supports_structured=supports_structured,
        )
