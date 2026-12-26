# Kestrel

Kestrel is a Telegram supervisor agent. You chat with it like an assistant; it decides when to start a background worker (a **subagent**), keeps track of what that worker is doing, and can answer questions like *"what are you doing?"* or *"how much time will it take?"* from live task state while the worker is still running.

Two subagents ship with it today:

| Subagent | Status | What it does |
| --- | --- | --- |
| `opencode` | Working | Runs the job-search worker: starts `opencode run`, drives Gemini Deep Research in a browser, and returns a link to a shared web page with matching jobs. |
| `general` | Placeholder | Dummy general-purpose worker. It reports phases and returns a stub acknowledgement. |

The supervisor's own chat model runs on **OpenRouter** (primary) with **Groq** as an automatic fallback.

---

## How it works

```
Owner (Telegram)
     │
     ▼
TelegramTransport ──► HandleMessageUseCase ──► LLMChain (OpenRouter ─► Groq)
  owner-only check         │                         │
                           │   JSON decision ◄───────┘
                           │   (chat / start_job_search / start_task / cancel_task)
                           ▼
                       TaskManager ──► SubagentPort (opencode | general)
                           │                 │
                           ▼                 ▼
                    TaskRegistryPort   progress phases, result, error
                     (live state)            │
                           ▲                 ▼
                           └──── finish notification + status answers
```

1. **Every owner message** builds a system prompt containing the current time, the live task state (active task + last finished task), and the available subagents.
2. The supervisor LLM returns **one JSON object** choosing an action (`chat`, `start_job_search`, `start_task`, `cancel_task`). It never mutates state itself; the application layer validates the decision and executes it.
3. **Started tasks run in the background** (`asyncio.Task`). The subagent reports coarse progress phases (for example *opening Gemini* → *submitting the Deep Research prompt* → *waiting for the Deep Research report* → *creating the shareable web page* → *sharing the finished page*), which update the task registry.
4. While a task is running, any status question is answered **from the registry**: status, current phase, elapsed time, typical duration range, and whether it is running longer than usual.
5. When the task finishes, the owner is **notified automatically**. Tasks can also be cancelled mid-run, which kills the whole subprocess tree.
6. Only one task runs at a time; a second start request is answered with what is already running.

---

## Architecture

The backend follows hexagonal (ports & adapters) architecture. The domain and application layers know nothing about Telegram, HTTP APIs or subprocesses; every external concern is a port implemented by an adapter in `infrastructure/`.

```
src/kestrel/
├── domain/                         # framework-agnostic core
│   ├── models/
│   │   ├── task.py                 # TaskStatus, TaskSnapshot
│   │   ├── conversation.py         # ChatMessage, Role
│   │   └── supervisor.py           # SupervisorAction, SupervisorDecision
│   ├── ports/
│   │   ├── llm_port.py             # LLMPort
│   │   ├── chat_port.py            # ChatTransportPort (outbound messages)
│   │   ├── conversation_port.py    # ConversationPort (recent history)
│   │   ├── task_registry_port.py   # TaskRegistryPort (live task state)
│   │   └── subagent_port.py        # SubagentPort, SubagentInfo, SubagentOutcome
│   ├── clock.py
│   └── exceptions.py
├── application/                    # use cases and orchestration
│   ├── handle_message.py           # HandleMessageUseCase: one owner message -> one reply
│   ├── task_manager.py             # starts/cancels background tasks, notifies on finish
│   ├── status.py                   # human-readable task state (what the LLM reads)
│   ├── prompts.py                  # supervisor system prompt (rebuilt each message)
│   └── decisions.py                # forgiving JSON decision parser
├── infrastructure/                 # concrete adapters
│   ├── llm/
│   │   ├── openrouter_client.py    # OpenRouter backend (requests + retries)
│   │   ├── groq_client.py          # Groq primary/fallback models (groq SDK)
│   │   ├── chain.py                # LLMChain: ordered fallback behind one LLMPort
│   │   └── llm_factory.py          # builds the supervisor chain from settings
│   ├── subagents/
│   │   ├── opencode/               # real job-search worker (subprocess + parser)
│   │   │   ├── adapter.py          # OpencodeSubagent
│   │   │   ├── progress.py         # log lines -> progress phases
│   │   │   ├── result.py           # link / error extraction, allowed hosts
│   │   │   └── task_template.py    # task.md given to opencode
│   │   └── general.py              # dummy general-purpose worker
│   ├── state/
│   │   ├── in_memory_registry.py   # InMemoryTaskRegistry
│   │   └── in_memory_conversation.py
│   └── telegram/
│       └── transport.py            # TelegramTransport (owner-only, message splitting)
├── config/
│   ├── settings.py                 # the only place env vars are read (pydantic-settings)
│   └── logging_config.py           # console + rotating file, secret redaction
├── main.py                         # composition root: validates config, wires adapters
└── __main__.py
```

**Dependency rule:** `domain` imports nothing from Kestrel; `application` imports only `domain`; `infrastructure` implements domain ports; `main.py` is the only module that knows both concrete adapters and use cases.

Swapping a piece (another LLM provider, SQLite task store, a real general-purpose worker) means writing a new adapter for the existing port and registering it in `main.py` — no use case changes.

---

## Requirements

- Python **3.12** (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- An **OpenCode** CLI on `PATH` (or set `OPENCODE_CMD`) with browser tools, logged in to Gemini in the browser it opens
- A Telegram bot token from [@BotFather](https://t.me/BotFather) and your numeric Telegram user id
- An OpenRouter API key and/or a Groq API key (at least one is required)

## Setup

```bash
uv sync
cp .env.example .env
cp system_prompt.example.md system_prompt.md
```

Then edit:

1. **`.env`** — fill in `TELEGRAM_BOT_TOKEN`, `ALLOWED_USER_ID`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`.
2. **`system_prompt.md`** — replace the `[PLACEHOLDERS]` with your profile and preferences. Job searches are refused until every placeholder is filled. (This file is git-ignored so your personal profile stays local.)

## Run

```bash
uv run kestrel
# or
uv run python -m kestrel
```

On startup Kestrel validates its configuration and prints every problem at once (missing token, bad user id, non-positive timeout, ETA min > max, `opencode` not on `PATH`, no LLM key) and exits before touching Telegram if anything is wrong.

---

## Talking to Kestrel

| You say | What happens |
| --- | --- |
| "hey" / "what can you do?" | Normal chat reply. |
| "do a job search" | Starts the `opencode` job-search workflow in the background. |
| "what are you doing?" | Answers from live state: current phase and elapsed time. |
| "how much time will it take?" | Answers with the typical total range plus current phase and elapsed time. |
| "send me the link" | Returns the stored result (including the link) after the task succeeds. |
| "cancel it" / "stop" | Cancels the running task and kills its whole process tree. |
| Any other task request | Routed to the `general` subagent (placeholder for now). |

The supervisor LLM only chooses the action; the replies for starts, busy, cancels and finish notifications are formatted in code, so the model cannot invent progress, links or ETAs.

---

## Configuration reference (`.env`)

### Telegram

| Variable | Default | Meaning |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | — | Bot token from BotFather. Redacted from logs. |
| `ALLOWED_USER_ID` | — | Your numeric Telegram id. Every other user is ignored and logged. |

### Supervisor

| Variable | Default | Meaning |
| --- | --- | --- |
| `SUPERVISOR_CHAIN` | `openrouter,groq` | Backends tried left to right. Valid names: `openrouter`, `groq`. A backend without an API key is skipped. |
| `SUPERVISOR_HISTORY_TURNS` | `12` | Owner/supervisor exchanges kept as conversation history. |
| `SUPERVISOR_MAX_TOKENS` | `800` | Max completion tokens per supervisor reply. |
| `SUPERVISOR_TEMPERATURE` | `0.2` | Supervisor sampling temperature. |

### OpenRouter (primary)

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | API key. |
| `OPENROUTER_MODEL_NAME` | `openrouter/free` | `openrouter/free` auto-routes across available free models; specific `:free` model ids come and go. |
| `OPENROUTER_API_URL` | `https://openrouter.ai/api/v1/chat/completions` | Chat completions endpoint. |
| `OPENROUTER_TIMEOUT_SECONDS` | `30` | Request timeout. |
| `OPENROUTER_MAX_RETRIES` | `2` | Attempts per request (client errors are not retried). |
| `OPENROUTER_RETRY_DELAY_SECONDS` | `1.0` | Delay between attempts. |
| `OPENROUTER_SUPPORTS_STRUCTURED_OUTPUT` | `false` | Whether this backend should be offered for `response_format` requests. |

### Groq (fallback)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | — | API key. |
| `GROQ_PRIMARY_MODEL` | `openai/gpt-oss-120b` | First Groq model. |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Groq model used after the primary fails repeatedly. |
| `GROQ_TIMEOUT_SECONDS` | `30` | Request timeout. |
| `GROQ_MAX_RETRIES_PER_MODEL` | `2` | Attempts on the primary before switching to the fallback. |
| `GROQ_RETRY_DELAY_SECONDS` | `3.0` | Delay between attempts. |

If every backend in the chain fails, the owner gets a short "supervisor model unavailable" reply rather than a crash.

### opencode job-search subagent

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENCODE_CMD` | `opencode` | Executable name or full path. |
| `OPENCODE_ATTACH` | _(empty)_ | Optional URL of a running `opencode` server; passed as `--attach`. |
| `RUN_TIMEOUT_MIN` | `60` | Hard limit for one job-search run; the process tree is killed on timeout. |
| `ALLOWED_LINK_HOSTS` | `gemini.google.com,g.co,docs.google.com` | Only links on these hosts (or their subdomains) are accepted as results. |
| `SYSTEM_PROMPT_FILE` | `system_prompt.md` | Path (relative to the project root) of the research prompt. |
| `RUNS_DIR` | `runs` | Per-run directory: `task.md`, streamed `opencode.log`, worker's `result.txt`. |
| `JOB_SEARCH_ETA_MIN` | `10` | Lower bound of the typical job-search duration, in minutes (used when answering time questions). |
| `JOB_SEARCH_ETA_MAX` | `40` | Upper bound of the typical job-search duration, in minutes. |

### Logging

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Console level. Logs also go to the rotating file `kestrel.log`. Bot tokens and API keys are redacted; `httpx`/`httpcore` logs are kept at WARNING so the Telegram URL never leaks the token. |

### Streaming

| Variable | Default | Meaning |
| --- | --- | --- |
| `STREAM_ENABLED` | `true` | Stream supervisor chat replies token by token to Telegram. |
| `STREAM_EDIT_INTERVAL_SECONDS` | `1.0` | Minimum seconds between Telegram message edits while streaming (must be `> 0.3`). |
| `STREAM_MIN_CHARS_DELTA` | `20` | Minimum new characters before editing the Telegram message (must be `>= 1`). |

---

## Adding a subagent or swapping an adapter

1. Implement `SubagentPort` (`info`, `validate`, `run`) in `infrastructure/subagents/<name>.py`. Call `report(phase)` whenever the work enters a new stage so status questions stay meaningful, and clean up on `asyncio.CancelledError`.
2. Register an instance in `subagents` inside `build_runtime()` in `src/kestrel/main.py`. The supervisor prompt lists it automatically, and `start_task` can address it by `info.name`.
3. For a different LLM backend: implement `LLMPort.chat`, then add it to the chain in `infrastructure/llm/llm_factory.py` and allow its name in `SUPERVISOR_CHAIN`.
4. For persistent task state: implement `TaskRegistryPort` (for example SQLite or Redis) and replace `InMemoryTaskRegistry` in `main.py`.

## Tests

Test dependencies (`pytest`, `pytest-asyncio`) are already in the `dev` group; run them with:

```bash
uv run pytest
```

## Repository notes

- Task state, conversation history and the task registry are **in-memory** — they reset when the process stops. Run directories under `runs/` remain on disk.
- Only one instance of the bot may run per token; Telegram polling rejects a second copy with a `Conflict` error, which Kestrel logs clearly.
- `.env`, `.venv/`, `runs/`, logs, `system_prompt.md` and the legacy single-file bot (`bot.py`) are git-ignored.
