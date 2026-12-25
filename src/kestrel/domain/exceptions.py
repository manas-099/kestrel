"""Domain-level exceptions. Adapters translate third-party errors into these."""


class KestrelError(Exception):
    """Base class for every error raised by Kestrel's own layers."""


class ConfigError(KestrelError):
    """Invalid or incomplete runtime configuration."""


class LLMClientError(KestrelError):
    """An LLM backend (or the whole chain) failed to produce a response."""


class SubagentError(KestrelError):
    """A worker subagent could not start or crashed unexpectedly."""
