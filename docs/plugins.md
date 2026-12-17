# Plugin & Channel Developer Guide

The extension contract: how to write tool and preprocessor plugins, how a plugin reports errors and health, what the four shipped plugins do, and how a channel bridge talks to the daemon, including the outbound `/send` wire contract.

## Tool Plugins

A tool plugin is a Python file in `plugins.d/` that exports a `TOOLS` list. The built-in tools, the registry's truncation and sub-agents are described in [Tools](architecture.md#tools); the plugins that ship with the repo are listed in [Shipped Plugins](#shipped-plugins).

The loader (`LucydDaemon._init_tools`) scans `[tools] plugins_dir` — a relative one is relative to the directory of `lucyd.toml` ([Paths](configuration.md#how-configuration-loads)) — for `*.py` files in filename order, after the built-in tool modules.

### Exports

```python
from tools import ToolSpec

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="my_tool",
        description="What this tool does (shown to the LLM)",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
        function=my_tool_fn,
        max_output=0,                # optional: truncation limit in chars (0 = [tools] output_truncation)
        talkers=None,                # optional: gate to specific talker contexts (see below)
        ranked=False,                # optional: the result is ranked best first, so a cut keeps its head, never its tail
    ),
]
```

`ToolSpec` is a frozen dataclass — mypy catches misspelled fields, wrong types, and missing required fields at type-check time.

The `function` is normally an async callable; `ToolRegistry.execute` awaits a coroutine function and calls anything else directly, on the daemon's event loop: while a sync function runs, nothing else moves (the HTTP API, the bridges, the healthcheck), so a function that can take more than a moment is async and offloads its work, to a thread (`async_utils.run_blocking`) when what blocks is a child process or I/O with its own timeout, to a child process it can kill when it is Python code that might not return (`pdf_read`, `ocr`). A child that parses a file from outside (a decoder, a converter) gets `env=tools.shell._safe_env()`, the environment without the keys, as the Whisper plugin's `ffmpeg` does:

```python
async def my_tool_fn(query: str) -> dict:
    """Tool functions receive keyword args matching input_schema properties."""
    result = do_something(query)
    return {"text": result, "attachments": []}
```

Before the call, `_coerce_arguments` checks every argument whose property declares `string`, `integer`, `number`, `boolean` or `array`, whatever JSON type the model sent: a value of the declared type passes, a string of it is parsed (an array only from a JSON string), anything else is refused without calling the function, so a function can trust its annotations; each parsed string is counted (`Tool <name>: argument repaired: <keys>` at INFO, `lucyd_tool_argument_repairs_total`), the one repair left for a model's slip. An integer is a valid `number` and is passed unchanged; a `number` is only what a float holds finitely, so infinity and NaN (which JSON lacks but `json.loads` reads from `Infinity`, `NaN` or `1e999`, and `float()` from `"inf"` or `"nan"`) and an integer past float range are refused; a whole-valued float (`3.0`) for an `integer` arrives as an `int`; a boolean is never an `integer` or a `number`, nor `0`/`1` a `boolean`. `null` passes for every type, so an optional parameter the model sends as `null` arrives as `None`. A property of any other type (`object`, a union list) or with none is not checked. The error text the LLM gets for this and every other failure: [Plugin Errors, Retries, and Health](#plugin-errors-retries-and-health).

Return value: `{"text": "...", "attachments": ["/path/to/file"]}`. The `text` is shown to the LLM (truncated to the tool's limit). Attachments are included in the reply to the user — except in `agent` and `system` turns ([the voice trap](#voice--attachment-trap-in-agentself)). Any other return value is converted with `str()` and has no attachments. A tool that returns content fetched from outside the trust boundary (web pages, third-party API text) should fence it with `tools.wrap_untrusted(source, text)` — see [Context Building](architecture.md#context-building).

### Talker gating (`talkers`)

`ToolSpec.talkers: frozenset[Talker] | None` filters which tools the LLM is
told about per turn (`ToolRegistry.get_schemas_for_talker`). `None` (default) makes the tool visible in every
talker context. A frozenset gates it to specific talkers:

```python
ToolSpec(
    name="send_message",
    ...,
    talkers=frozenset({"agent", "user"}),   # offered on agent and user turns only
)
```

The members are the four `config.Talker` names — `user`, `operator`, `system`, `agent`. The loader runs no type check on a plugin file (CI's `mypy --strict` covers only the repo's own `plugins.d/*.py`), so `ToolRegistry.register` validates them: a gate naming anything else (`talkers=frozenset({"agents"})`) is refused with an ERROR naming the tool, the plugin file and the bad value, and the tool is not registered — a typo cannot silently gate a tool away from every turn. An empty gate (`frozenset()`) is refused the same way: it is a valid `frozenset[Talker]`, so the type checker passes it, and it reaches the same end of matching no turn at all.

Use this when a tool only makes sense in a specific context: a tool the model can see where it does not apply invites wrong-tool calls (`send_message` in a maintenance pass, where nothing can deliver it). The gate also holds at dispatch. The gated built-ins are `send_message` and the five tools that leave something the agent keeps (`memory_write`, `memory_forget`, `record_episode`, `remind_user`, `schedule_self_task`: `config.KEEPING_TALKERS`, every talker but `operator`), and the pipeline narrows `send_message` further, withholding it from a user turn that has no interim sink — [Tools](architecture.md#tools). The request still lists a gated tool, so every talker's prefix is the same: the Anthropic wire removes it after the turn's row, every other wire leaves it out.

### Voice / attachment trap in agent:self

Every `agent` and `system` turn (`agent:self` scheduled tasks, `system:maintenance` passes, …) has a silent reply: `MessagePipeline._deliver_reply` forces `silent=True` for every talker in `EPHEMERAL_TALKERS` (`system`, `agent`). An attachment a tool returns there — a `tts` voice note, an mp3 path — goes nowhere. A tool can tell which turn it is in: `tools.dispatching_talker()` returns the talker `MessagePipeline._run_agentic` published for this turn (`""` outside a turn; a tool a `run_script` child calls over `/api/v1/tool/invoke` sees the talker of the turn that ran the script), and both tts plugins, `elevenlabs.py` and `mistral_tts.py`, branch their result text on it rather than claiming a delivery that did not happen: a user turn's reply carries the file when the turn ends (the result says the framework sends it, and that handing it to `send_message` only adds a call), an agent turn is told to hand it to `send_message` (the one result that carries the call's form; the shared description names the tool without it), and any other talker is told nothing went out and nothing there can send it. A sub-agent inherits the spawning turn's talker, so that case belongs in the tool description. In those turns the right pattern is **generate the artifact with your tool, then call `send_message` with the artifact path as an attachment** (`send_message` is offered in `agent` and `user` turns, see above). Document this in any plugin tool whose output is user-facing.

### Dependency Injection

If your plugin defines a `configure()` function, it's called once at startup, before its `TOOLS` are registered, with inspect-based injection. Only parameters whose name is one of the keys below are passed; a `**_` catch-all receives nothing, so don't give an unrelated parameter one of these names. Name your parameters to match available dependencies:

```python
def configure(config, metering=None, converter=None, **_):
    """Called once at startup. Pull what you need by parameter name."""
    import tomllib
    # Plugin-local config — lives next to the plugin, not in lucyd.toml
    toml_path = Path(__file__).parent / "my_tool.toml"
    if toml_path.exists():
        with toml_path.open("rb") as f:
            cfg = tomllib.load(f)
    # Or use config.raw() for simple settings in lucyd.toml
    # _my_setting = config.raw("tools", "my_tool", default={}).get("setting", "")
```

Available dependencies:

| Parameter | Type | Description |
|---|---|---|
| `config` | `Config` | Daemon configuration. Use `config.raw("section", "key")` for plugin-specific config. |
| `provider` | `LLMProvider` | Primary LLM provider instance |
| `session_mgr` | `SessionManager` | Session manager |
| `session_manager` | `SessionManager` | Alias for `session_mgr` |
| `tool_registry` | `ToolRegistry` | Tool registry (for introspection) |
| `capability_store` | `CapabilityStore` | Capability store behind `run_script`'s `/api/v1/tool/invoke` RPC (`tool_rpc.py`) |
| `skill_loader` | `SkillLoader` | Skill loader |
| `on_skills_rescanned` | `Callable[[], None]` | Called by `skills.py` after a `load_skill` miss rescans (the SIGUSR1 handler calls the same daemon method itself) so the daemon regenerates TOOLS.md from the new snapshot |
| `memory` | `MemoryInterface \| None` | Memory interface, or `None` without a memory backend (when one is built: [Memory](architecture.md#memory)) |
| `pool` | `asyncpg.Pool \| None` | PostgreSQL connection pool — the DSN is required, so a running daemon always passes one |
| `get_provider` | `Callable[[str], LLMProvider]` | `get_provider(role)` — the provider of the `[models.<name>]` section the role runs on (`config.MODEL_ROLES`, `Config.model_section`) |
| `cost_context_for` | `Callable[[str, str, str], CostContext]` | `cost_context_for(role, session_id, call_type)` — the `CostContext` that meters a call on `get_provider(role)`: the rates, currency and model of the `[models.<name>]` section that provider was built from (primary for an unrouted role or a failed route), attributed to the given session and `call_type`. `sessions_spawn` meters its sub-agent loop with it. |
| `session_getter` | `Callable[[], Session \| None]` | Returns the pipeline's current session (`None` before the pipeline exists) |
| `start_time` | `float` | Daemon start timestamp |
| `metering` | `MeteringDB` | Cost tracking DB |
| `converter` | `CurrencyConverter \| None` | Converts provider-native costs to EUR; `None` when `[conversion]` sets neither `api_url` nor a `static_rate` other than 1.0 |
| `bridges_primary` | `str` | Active outbound bridge name from `[bridges] primary` (`""` if unset). Pass to `bridge_client.send_to_user`. |
| `http_auth_token` | `str` | Value of the env var named by `[http] token_env` (conventionally `LUCYD_HTTP_TOKEN`). Used as the bearer for bridge `/send` calls. |
| `user_session_key` | `str` | `f"user:{config.user_name}"` — target for `SessionManager.append_outbound_to_user`. |
| `allowed_paths` | `list[str]` | Resolved `[tools.filesystem] allowed_paths`. Reuse for path validation in tools that take file paths. |
| `http_client` | `httpx.AsyncClient` | Shared httpx client for proactive outbound. |
| `pipeline_lock_factory` | `Callable[[str], asyncio.Lock]` | Returns the per-session asyncio.Lock for the given session key (raises `RuntimeError` if called before the pipeline is built, i.e. from `configure()`). Hold it before cross-session writes. |

### Gating

Tools are only registered if their name appears in `[tools] enabled` in `lucyd.toml`:

```toml
[tools]
enabled = ["read", "write", "exec", "my_tool"]
```

A registered plugin tool is also offered to a sub-agent `sessions_spawn` starts on a turn its talker gate offers it to (the helper inherits the turn's talker), unless it is listed in `[tools] subagent_deny` — see [`[tools]`](configuration.md#tools) for when to add it.

A plugin whose `configure()` declared it unconfigured (`mark_unconfigured`, see [Plugin Errors, Retries, and Health](#plugin-errors-retries-and-health)) registers none of its tools and none of its non-critical preprocessors, and still shows in `GET /api/v1/plugins` with `configured: false`. A **critical** preprocessor of it registers after every plugin file has loaded, under a name no configured plugin took, so that its input gets the fallback text instead of passing through unprocessed — the rule and its log lines are under Gating in [Preprocessor Plugins](#preprocessor-plugins). An unconfigured plugin that registers nothing gets `Plugin <file> is not configured: none of its tools or preprocessors are registered` at INFO.

`configure()` runs whatever `[tools] enabled` says, so a configured plugin whose tools are all absent from that list builds its client and registers nothing — `configured: true` reports its setup, not its use. What it registered is the `tools` and `preprocessors` lists of its health record, which the loader fills after registering ([Health](#plugin-errors-retries-and-health)); both are empty for such a plugin, and the `tools` list is also empty for one that lost a duplicate name to an earlier file.

A tool name registers once, and the first registration wins (`ToolRegistry.register`): a later tool of the same name is refused with a warning naming both sources (`Tool '<name>' from <file> not registered: the name is already registered from <source>`). Plugins load after the built-in modules and in filename order, so a plugin tool named like a built-in is refused and the built-in stays, and of two configured plugins exporting the same name the earlier file keeps it. The shipped tts pair is the case in point (see [Shipped Plugins](#shipped-plugins)).

### Reference Implementation

See `plugins.d/elevenlabs.py` — ElevenLabs text-to-speech. Shows plugin-local TOML config loading via `tomllib` with every value's type checked before use, SDK integration wrapped in `run_plugin_op`, `mark_configured` / `mark_unconfigured`, cost tracking via `metering.record(cost_override=...)` billed to the calling session through `tools.dispatching_session()`, and structured result with file attachment.

### Audio tags — voice only

A tts script may carry voice-direction tags (`[sighs]`, `[laughs softly]`, `[whispers]`, …) that an expressive model performs instead of reading. The closed list is `plugins.AUDIO_TAGS`, with the language marks of `plugins.LANGUAGE_MARKS` (below); together they are the single source for three rules. Which bracket is a tag is decided once, by `plugins.is_audio_tag`, for the voice and the text alike, so text delivery never shows a tag the voice would have performed: case is ignored, spaces or tabs may pad the words and separate those of a multi-word tag (`[ Laughs  softly ]`), the words are otherwise exact, and a bracket followed by `(` is a markdown link, never a tag.

- **The ElevenLabs tts plugin keeps only listed tags.** `elevenlabs.py::_voice_script` drops every other bracket before rendering (other accent and sound-effect tags never reach the voice), and drops all of them for a model outside Eleven v3, which would read them aloud. A script with no words left once those brackets are dropped — nothing at all, or only the listed tags a v3 model keeps — is rejected with `PluginInvalidInput` before it is sent. The tool description lists the tags, generated from `AUDIO_TAGS`. **`mistral_tts.py` strips them instead** (`plugins.strip_audio_tags`), because whether a Voxtral voice performs a tag or reads the bracket aloud is unverified and a tag read aloud is the worse failure; a script left empty by that strip is rejected with `PluginInvalidInput`, and brackets that are not tags are left alone.
- **No text the user reads carries one.** `plugins.strip_audio_tags` runs on the reply in `MessagePipeline._deliver_reply` (after the voice backstop, so a voice turn answered in text is still spoken with its tags) and on every `bridge_client.send_to_user` text (`send_message`, `/api/v1/outbound/send`, the inbound-reply fallback). Each strip logs `Stripped audio tags from …`.
- **Language marks.** In an English script a German word or name is said as English unless a mark directs it. `plugins.LANGUAGE_MARKS` holds `[german]` (right before the word) and `[english]` (right after it, where English goes on), the operator's form, and `[German accent]` / `[strong German accent]`, the accent form ElevenLabs documents for Eleven v3 (experimental). They are audio tags in every rule here (`is_audio_tag`): kept for Eleven v3, cut for any other model and by `mistral_tts.py`, stripped from every text the user reads, not counted by `max_words`. The tts description tells the model when and how to set them, the operator's form first. No mark was rendered in the deployed voice; the comment above `LANGUAGE_MARKS` says what each rests on.
- **A tl;dr line is text, never voice.** A line that opens with a tl;dr (`plugins.is_tldr_line`: any case and spelling, `TL;DR:`, `tldr -`, `tl; dr`, behind markdown or a list marker, `**tl;dr:**`, `> tl;dr`) is the bottom line a text closes on, and nothing spoken carries one. Both tts plugins cut every such line from a script before anything else reads it (each with its own copy of the pattern, held equal to the framework's by a test: a plugin synced to a deployment may also run on an older framework build, after a rollback, so it imports no newer helper; the `max_words` check counts the script without the line), log `cut N tl;dr line(s) from the script`, and add one sentence to the result naming the cut; a script that is nothing but such lines is rejected with `PluginInvalidInput`. The voice backstop keeps a text's closing tl;dr line on screen and out of the voice (`pipeline._split_for_ear`). A tl;dr named inside a line is speech.
- **The list is closed so stripping is exact.** Written cues such as `[Pause]` in a talk script, `[Name]` placeholders and markdown links are not tags and pass through untouched. Add a tag only after rendering it in the deployed ElevenLabs voice and confirming it is performed, not read — that measurement is what `AUDIO_TAGS` records, and it says nothing about any other engine. `LANGUAGE_MARKS` is the one set added without that render, and says so where it is defined.

## Preprocessor Plugins

Preprocessors run before the agentic loop, and only for messages that carry attachments. They claim and transform attachments before the agent sees them.

### Exports

```python
from plugins import PreprocessorSpec

PREPROCESSORS = [
    PreprocessorSpec(
        name="stt",
        fn=preprocess_audio,
        critical=True,            # Critical preprocessors fall back to fallback_text on failure
        fallback_text="[voice message — transcription failed]",
    ),
]
```

`PreprocessorSpec` is a frozen dataclass — mypy catches type errors at type-check time. The loader (`LucydDaemon._init_tools`) skips, with a warning, entries that aren't `PreprocessorSpec` instances.

### Interface

```python
async def preprocess_audio(
    text: str, attachments: list[Any], config: Any,
) -> tuple[str, list[Any]]:
    """
    Receives: message text, list of Attachment objects, daemon config.
    Returns: (modified text, remaining attachments).

    Claim attachments you handle. Pass through ones you don't.
    Raise plugins.PluginError subclasses on failure. Wrap backend calls
    in plugins.run_plugin_op for retry + plugin metrics; the dispatch
    applies fallback_text and emits the preprocessor metrics.
    """
    remaining = []
    for att in attachments:
        if att.content_type.startswith("audio/"):
            transcription = await transcribe(att.local_path)
            text = f"{text}\n[transcription]: {transcription}"
        else:
            remaining.append(att)
    return text, remaining
```

For STT specifically, use `plugins.transcribe_audio_attachments(text, attachments, transcribe)` with a `transcribe(local_path, content_type)` coroutine — it implements the standard claim-and-append pattern with the right tagging: each audio attachment appends `[voice message, saved: <path>]: <text>` (when the attachment's `is_voice` is set) or `[audio transcription, saved: <path>]: <text>`.

A failed transcription costs its own attachment only: that envelope reads `…]: transcription unavailable` (a `PluginEmptyOutput`, where the transcriber answered with no words, reads `…]: no speech heard: …` and asks for the recording again, since an empty answer is nearly always a silent recording) and the batch goes on, so a transcript already made — and already billed, since a plugin meters inside `transcribe` — is never discarded, and a second voice note still gets its turn. `PluginNotConfigured` is the exception: raised before any backend call and the same verdict for every attachment, it propagates whole and the dispatch below applies the registered `fallback_text`.

### Execution Model

- Preprocessors run **in plugin-file order** (alphabetical by filename within `plugins.d/`, a file's own in declaration order), including a critical preprocessor registered for an unconfigured plugin (Gating below)
- Each receives the output of the previous one
- On `PluginError`: a `critical` preprocessor appends `fallback_text` (or `[<name> processing failed]` when it is empty) to the text; a non-critical preprocessor logs, counts the error and continues
- A failure leaves the attachments alone — the raise means the preprocessor's return never landed, so the list it was handed is still the live one. The rest of the loop is offered it, and whatever nothing claims reaches `_process_attachments` and is labelled there
- On `(TimeoutError, RuntimeError, OSError)`: same handling as `PluginError`; any other exception propagates out of `MessagePipeline._run_preprocessors` and fails the message — in the message loop, through its [per-item guard](architecture.md#message-flow)
- If no attachments remain after a preprocessor, the remaining preprocessors are skipped
- If no preprocessors are registered, or the message has no attachments, text/attachments pass through unchanged
- The turn's session is already open when a preprocessor runs, so one that bills its own API call reads `tools.dispatching_session()` for the id its `metering.costs` row carries — whisper's `transcription` rows do ([Cost Tracking](architecture.md#cost-tracking))
- Every run counts in the preprocessor metrics (`metrics.py`)

### Dependency Injection

Preprocessor plugins use the same `configure()` DI pattern as tool plugins. A single plugin file can export both `TOOLS` and `PREPROCESSORS`.

### Gating

Every `*.py` file in `plugins.d/` is imported. A file that exports neither a `TOOLS` nor a `PREPROCESSORS` list is skipped; for every other file `configure()` is called regardless of `[tools] enabled`. Preprocessors are not gated by `[tools] enabled`; only tool registrations from `TOOLS` are filtered by the enabled list. A preprocessor name registers once, as a tool name does ([Gating](#gating) under Tool Plugins) — a later plugin's preprocessor of the same name is refused with a warning naming both plugin files, so one preprocessor runs per name and the `name` label of the preprocessor metrics (`metrics.py`) points at one plugin. An exception while importing or configuring a plugin is logged (`Plugin: failed to load …`) and that plugin is skipped; the daemon starts without it.

A plugin that declared itself unconfigured registers no non-critical preprocessor. Its **critical** preprocessors are held back until every plugin file has loaded, then each registers under a name no configured plugin took — so an unconfigured plugin never takes a name from a configured one, whatever the file order; of two unconfigured plugins exporting the same critical name, the earlier file's registers. Each such registration logs one WARNING, `Plugin <stem> is not configured: its critical preprocessor '<name>' is registered only to answer every attachment it handles with its fallback text '<text>'. …`, and the health record lists the name under `preprocessors` beside `configured: false`. Registering nothing instead would let that input reach the agent unprocessed and unannounced — a voice note untranscribed, with no envelope, no fallback text and no voice cue, behind one startup line. The contract this relies on: when its plugin is unconfigured, a critical preprocessor raises `PluginNotConfigured` for every attachment it would claim and leaves every other input alone, so the [execution model](#execution-model) appends its `fallback_text`. The shipped STT plugins do this through `transcribe_audio_attachments`, whose `transcribe` raises before any backend call; a message without audio never reaches `transcribe`.

### Reference Implementation

See `plugins.d/whisper.py` — Whisper speech-to-text, a `critical=True` preprocessor with its own `fallback_text`. It claims audio attachments through `transcribe_audio_attachments`, runs each backend call inside `run_plugin_op` with SDK errors mapped onto `PluginError` subclasses, and records cost via metering, billed to the turn's session (OpenAI backend).

## Plugin Errors, Retries, and Health

Plugins raise typed `plugins.PluginError` subclasses and never return error-shaped strings. Each class carries a `code` (Prometheus label), `retryable` (whether `run_plugin_op` retries it) and `user_safe` (whether the message reaches the agent verbatim):

| Class | `code` | `retryable` | `user_safe` |
|---|---|---|---|
| `PluginError` | `plugin_error` | no | no |
| `PluginNotConfigured` | `not_configured` | no | no |
| `PluginInvalidInput` | `invalid_input` | no | yes |
| `PluginTransient` | `transient` | yes | no |
| `PluginUpstream` | `upstream` | yes | no |
| `PluginAuth` | `auth_failed` | no | no |
| `PluginQuota` | `quota_exceeded` | no | no |
| `PluginEmptyOutput` | `empty_output` | no | no |

- **Tools.** `ToolRegistry.execute` turns a `PluginError` into `Error: <message>` when `user_safe`, otherwise `Error: Tool '<name>' is unavailable right now.` An argument `_coerce_arguments` refuses (the function is not called) and a `TypeError` from the call both become `Error: Invalid arguments for '<name>': …`; a refusal reads `<key> must be <type>, got <repr>`, the repr cut at `_REFUSED_VALUE_ECHO_CHARS` characters with `…(+N chars)` counting the rest, in the tool error and in the `argument coercion failed` warning alike; any other exception becomes `Error: Tool '<name>' failed (<ExceptionType>). …`. Every call to a registered tool counts in the tool metrics (`metrics.py`).
- **Preprocessors.** See the execution model above.
- **Retries.** `run_plugin_op(plugin, operation, fn, *args, retry_max=2, retry_backoff=1.0, **kwargs)` awaits `fn`, retries a `retryable` error up to `retry_max` times with `retry_backoff` seconds between attempts, and re-raises the final error. It records the `lucyd_plugin_*` call and duration metrics once per call and the retry metric per retry (`metrics.py`). An exception that is not a `PluginError` propagates without retry or metrics.
- **Health.** `configure()` must end every path with `mark_configured(plugin, backend="")` or `mark_unconfigured(plugin, backend="")`, where `plugin` is the file's stem (`elevenlabs` for `elevenlabs.py`). That sets the `lucyd_plugin_configured` gauge (`metrics.py`) and the entry `GET /api/v1/plugins` returns (`api.py`). A plugin that declares neither gets the startup warning `Plugin <stem> did not declare configured state`; it still runs. One that declares `mark_unconfigured` registers no tools, and no preprocessor except a critical one whose name no configured plugin took (Gating under [Preprocessor Plugins](#preprocessor-plugins)).
- **What the plugin registered.** The health record also carries `tools` and `preprocessors`: the names the loader registered from that plugin. A plugin does not fill them — the loader calls `plugins.record_registrations(stem, tools, preprocessors)` once it has registered, and both `mark_` functions reset them, so a re-run of `configure()` cannot leave a stale name behind. A plugin that declared no state is absent from the registry, and a registration recorded for it is dropped with it.

## Shipped Plugins

The repo's `plugins.d/` carries four optional plugins. Each reads `<name>.toml` from its own directory: copy it from the `<name>.toml.example` beside the plugin, which lists every key with its default and says what leaves the plugin inactive.

The two tts plugins check the type of every value they read. A key that holds the wrong TOML type (`per_1k_credits = "0.2"`, `timeout = "60"`) leaves the plugin inactive with one warning naming each bad key, the file and the type expected — `<file> holds a value of the wrong type — cost.per_1k_credits = '0.2' is str, expected a number` — so no `tts` tool is registered at all. Unchecked, the value would reach the SDK or the cost arithmetic mid-call, and the agent would read the resulting `TypeError` as `Invalid arguments for 'tts'`. `elevenlabs.py` refuses a whole number below its least value the same way (`max_concurrent` and `max_request_chars` under 1, `max_reading_chars` under 0).

- **`elevenlabs.py`** — tool `tts`: text-to-speech through the ElevenLabs SDK, returned as an audio file attachment; keeps only listed [audio tags](#audio-tags--voice-only). With `max_words` set, a script longer than that (audio tags not counted) goes back to the model once, unrendered and unbilled, naming its length, a reading first for an answer the user asked to hear at length, else the short version with the detail as text; the next script from the same session renders whatever its length, so a turn never dead-ends. The voice backstop's script is never sent back (`tools.voicing_reply`): it is a reply already written, with nobody left to shorten it. `ends_turn: true` (a tool argument) says the note is the whole answer: the agentic loop ends the turn once it has rendered ([Loop control](architecture.md#loop-control-and-loopguard)); the render does not change with it (both voice plugins take it). A reading (`reading: true`: what the user asked to hear in full, a text read out or the agent's own answer asked for at length, in one call) is never sent back for length: it is cut at sentence ends into the fewest requests of at most `max_request_chars` characters (Eleven v3 offers no request stitching, so the parts render apart), rendered one after another, and returned as one file or the parts in reading order, which the reply's attachments keep; a reading past `max_reading_chars` is refused with its count, and a part that fails removes the parts before it. At most `max_concurrent` requests go to ElevenLabs at once, from every turn and the voice backstop together (the tool calls of one reply run at once, and ElevenLabs refuses each request past the plan's concurrency limit); a call past it waits for a slot. A 429 (ElevenLabs's rate, concurrency and busy refusals) is `PluginTransient`, retried; used-up credits (a 402, or a 401/403 whose `detail.status` is `quota_exceeded`) are `PluginQuota`, not retried. ElevenLabs bills credits, not characters: each request that renders is metered in the credits its response names in the `character-cost` header (the SDK's `with_raw_response.convert`), and one without a number there at the script's characters times `[cost.credits_per_char]` for its model (1.0 for a model not listed, ElevenLabs's list rate), its row marked `error_type` `credits_estimated`; the `metering.costs` row, written only while `[cost] per_1k_credits` is above 0, holds the credits as `input_tokens` and costs them at that rate ([Cost Tracking](architecture.md#cost-tracking)). Each render logs one INFO line with its characters and the header's number (`ElevenLabs: rendered N characters on <model>, character-cost C`), or the estimate (`…, no character-cost header: K credits estimated at R a character`), never the header's text. Keys: [`elevenlabs.toml.example`](../plugins.d/elevenlabs.toml.example).
- **`mistral_tts.py`** — tool `tts`: text-to-speech through the Mistral Voxtral speech API (`/v1/audio/speech`, over httpx), returned as an audio file attachment; strips [audio tags](#audio-tags--voice-only) from the script, Voxtral's tag support being unverified. Keys: [`mistral_tts.toml.example`](../plugins.d/mistral_tts.toml.example).
- **`whisper.py`** — preprocessor `stt`, critical (fallback text `[voice message received — transcription unavailable]`): transcribes audio attachments through the OpenAI SDK (`backend = "openai"`) or a whisper.cpp server (`backend = "local"`). Unconfigured, and with no configured plugin serving `stt`, it answers every audio attachment with that fallback text. Keys: [`whisper.toml.example`](../plugins.d/whisper.toml.example).
- **`mistral_stt.py`** — preprocessor `stt`, critical (same fallback text as `whisper.py`): transcribes audio attachments through the Mistral SDK (Voxtral); meters on the `prompt_audio_seconds` the response reports, falling back to an estimate from the file size. Unconfigured, and with no configured plugin serving `stt`, it answers every audio attachment with that fallback text. Keys: [`mistral_stt.toml.example`](../plugins.d/mistral_stt.toml.example).

**Deploy only one tts plugin, and only one stt plugin.** Each pair shares a name — tool `tts`, preprocessor `stt` — and a name registers once ([Gating](#gating)). An inactive plugin never takes a name from a configured one, so with one of a pair configured that one serves the name whatever its file order. With both configured the earlier file keeps the name and the startup log warns about the other: `elevenlabs.py` serves `tts`, and `mistral_stt.py` is the only `stt` that runs (`whisper.py` does not stand in when it fails). With neither stt plugin configured, `mistral_stt.py`'s `stt` registers only to answer each voice note with the fallback text, and the startup log warns about it (Gating under [Preprocessor Plugins](#preprocessor-plugins)).

## Channel Bridges

A channel bridge is a standalone process that speaks HTTP to the daemon. It runs from the framework tree (the deployment starts `channels/telegram.py` or `channels/email_bridge.py` as a process of its own) but imports only these framework parts: `channels.bridge_outbound_server.build_outbound_app` (the Telegram bridge also its `Undeliverable` and `utf16_len`), `bridge_client.BRIDGE_LIMITS`, `hardening.set_non_dumpable`, and in the Telegram bridge the `exit_filter` client ([`[bridges] exit_socket`](configuration.md#bridges)). The picture is [HTTP Core + Bridge Pattern](diagrams.md#8-http-core--bridge-pattern).

Bridges are bidirectional:
1. **Inbound**: poll the external source (Telegram getUpdates, IMAP), drop every message from a sender the section does not accept ([Accepted senders](configuration.md#channels)), POST the rest to `/api/v1/inbound/telegram` or `/api/v1/inbound/email` (request, response and status codes: the handlers in `api.py`), and deliver the reply, plus any `attachments` in the response, via the channel; a 202 means the agent has the message and its reply follows through the bridge's `/send` listener, so the bridge delivers nothing and sends no notice. Mark a voice note's attachment item `is_voice: true` so STT can tell it from an audio file ([Interface](#interface)). The Telegram bridge sends a chat action (`typing`, or `record_voice` for a voice note) before the POST and repeats it every `CHAT_ACTION_INTERVAL` until the daemon answers: Telegram shows an action for five seconds at most, and a message delivered mid-turn through the `/send` listener clears it. An action Telegram refuses or that fails to send is logged at debug level and never fails the turn. A reply the bridge cannot deliver is reported as `POST /api/v1/system/event` with `sender: "error"`. The email bridge keeps that state in the mailbox: it searches `UNSEEN` and addresses every message by UID (a sequence number is renumbered by an EXPUNGE and means nothing to the next poll's connection), fetches with `BODY.PEEK` so the server sets no flag, and flags a message `\Seen` only once it is finished with it — mail the daemon rejected (a status other than 200 and 202), or whose SMTP reply failed, stays unread and is offered again at the next poll.
2. **Outbound**: run a `POST /send` listener on the bridge's localhost port ([contract below](#outbound-send-contract)). The daemon calls it through `bridge_client.send_to_user` for every proactive delivery; which paths deliver and how a delivery is mirrored into the user session: [Outbound Delivery](architecture.md#outbound-delivery).

Each bridge reads its own top-level section (`[telegram]`, `[email]`) of the same `lucyd.toml`, found through the `LUCYD_CONFIG` env var; keys and format rules are in [Channels](configuration.md#channels) and [`lucyd.toml.example`](../lucyd.toml.example).

**The daemon address and token come from `[http]`.** A bridge runs beside the daemon, so it reaches it on `127.0.0.1` at `[http] port` (`DAEMON_URL` in `channels/telegram.py`, `URL` in `channels/email_bridge.py`) and sends the value of the variable `[http] token_env` names as the bearer on every call — inbound messages and `system:error` reports — because that is the value the daemon compares against. Its `/send` listener expects the same value, which is the one `bridge_client.send_to_user` sends. Both are resolved by the bridge's own `load_config()` from the file `LUCYD_CONFIG` points at, and fall back to the framework defaults ([`[http]`](configuration.md#http)). The Telegram bridge resolves `[paths] data_dir` there too, for the directory it saves inbound media in ([`[paths]`](configuration.md#paths)).

### Outbound /send contract

Every bridge implements the same shape via the shared helper
`channels.bridge_outbound_server.build_outbound_app(...)`:

```
POST http://127.0.0.1:<bridge_port>/send
Authorization: Bearer <the daemon's token>
Content-Type: application/json

{
  "text": "...",
  "attachments": [
    {"filename": "...", "content_type": "...", "data_b64": "..."}
  ]
}

200 OK { "delivered": true }
400/401/422 { "error": "..." }
```

**Bridge side.** A wrong or missing token (or an empty bridge token) gets `401`. `400` covers invalid JSON, a body that is not an object, a non-string `text`, an `attachments` that is not a list, a body with neither text nor attachments, and any attachment item the listener cannot send: one that is not an object, one whose `filename` is not a non-empty string, one without a non-empty `data_b64`, and invalid base64. The error names the item by index and filename, and an item carrying the inbound `data` key instead of `data_b64` is told so. Nothing is delivered when any item fails, because `200 {"delivered": true}` is what the daemon records in the user's session — an item silently skipped would be a message the agent believes it sent. The listener ignores `content_type` (a missing `filename` becomes `attachment`), and sends the text as the caption of the first attachment, the others without one (text alone goes out as a message). A text longer than the bridge's caption limit, which the channel would refuse, goes out first as a message and every attachment follows without a caption: Telegram's limit is 1,024 UTF-16 code units — its unit for text (core.telegram.org/api/entities): a code point outside the BMP, an emoji, counts two, so `utf16_len` in `channels/bridge_outbound_server.py` measures it, not `len()` — `CAPTION_LIMIT` in `channels/telegram.py`, the same limit its inbound replies are checked against; email has none. A message the bridge refuses to deliver — its `send_text` / `send_attachment` raised `Undeliverable` (`channels/bridge_outbound_server.py`), as the Telegram bridge does for a text its exit filter held back ([`[bridges] exit_socket`](configuration.md#bridges)) — gets `422` with the reason, which names nothing the channel may not carry. Any other exception they raise — a failed channel delivery — is answered by aiohttp with `500` (`504` for a `TimeoutError`). The listener accepts a body of up to the bridge's attachment cap × 4/3 (base64) + 64 KiB; aiohttp answers a larger one with `413`. Outbound items carry the bytes in `data_b64`; the inbound endpoints' attachment items use `data` instead.

**Daemon side.** `bridge_client.send_to_user` is the only caller. It strips [audio tags](#audio-tags--voice-only) from the text, looks the `[bridges] primary` name up in `BRIDGE_LIMITS` and POSTs the body to `http://127.0.0.1:<port>/send` with a 15 s timeout. Its bearer is the daemon's own token — the value of the variable `[http] token_env` names, which is the value the bridge's listener resolves from the same key. An empty primary (`no primary bridge configured`), a name not in `BRIDGE_LIMITS` (`unknown bridge: <name>`), a transport error or any non-2xx answer raises `BridgeDeliveryError`, whose message carries the bridge's own `error` with the status when its answer has one (`telegram delivery failed: 422: send held back: …`); what each caller then does: [Outbound Delivery](architecture.md#outbound-delivery).

**Ports and caps.** `bridge_client.BRIDGE_LIMITS` is the single source for both sides. The bridge binds its port on `127.0.0.1` and sizes its body limit from the cap; the daemon calls that port, and `send_message` refuses a file over the primary's cap before sending it. `/api/v1/outbound/send` and the inbound-reply fallback do not check the cap — for them the listener's `413` is the check.

| Bridge | Port | Max attachment |
|---|---|---|
| `telegram` | 8101 | 52,428,800 bytes (50 MiB, the Bot API cap) |
| `email` | 8102 | 20,971,520 bytes (20 MiB, the Proton cap) |

### Adding a Channel

The bridge process owns its own credentials; the daemon never calls a
channel's API directly. Adding a new channel:
1. Implement inbound polling + POST to the daemon (existing pattern). The daemon only routes `/api/v1/inbound/telegram` and `/api/v1/inbound/email` (`/api/v1/inbound/whatsapp` is reserved and answers `501`), so a new channel also needs its route in `HTTPApi`.
2. Add a row to `BRIDGE_LIMITS`.
3. Build the listener with `build_outbound_app(token=..., recipient=..., send_text=..., send_attachment=..., max_attachment_bytes=..., caption_limit=...)` (keyword-only; `recipient` is the single user's chat id or address; `caption_limit` is the longest attachment caption the channel accepts, left out when it has no limit) and serve it on `127.0.0.1:<BRIDGE_LIMITS port>` from your bridge's `main()` alongside the poll loop, as `channels/telegram.py::_start_outbound_server` does. Like the reference bridges, resolve `token` from the variable `[http] token_env` names, and call `hardening.set_non_dumpable()` first in `main()`: the process holds the daemon's bearer and the channel's own secret in its environment.
4. Start it and route to it. Run it beside the daemon as a process of its own, a script like the shipped bridges (`python3 channels/<name>.py`), and add it to whatever starts the daemon's other processes; a module under `channels/` must not carry a stdlib module's name — a bridge runs as a script, so `channels/signal.py` would answer every `import signal` in that process, its libraries' included. Set `[bridges] primary = "<name>"` to send proactive outbound through it; the value is not checked at load, so a name missing from `BRIDGE_LIMITS` fails at the first delivery.

### Reference Implementations

| Bridge | File | Config section | Complexity |
|---|---|---|---|
| **Telegram** | `channels/telegram.py` | `[telegram]` | Full-featured: long polling, reconnect backoff, media groups, photo albums, contacts |
| **Email** | `channels/email_bridge.py` | `[email]` | IMAP polling + SMTP reply |

Use Telegram as the reference for production bridge patterns (error handling, reconnection, outbound listener wiring).

## Custom Metrics

Plugins can register custom metrics with `prometheus_client` (a required dependency):

```python
import metrics

if metrics.ENABLED:
    from prometheus_client import Counter

    MY_METRIC = Counter(
        "lucyd_plugin_myplugin_operations_total",
        "Description of what this counts",
        ["label1"],
    )

async def my_tool_fn(query: str) -> dict:
    if metrics.ENABLED:
        MY_METRIC.labels(label1="value").inc()
    return {"text": "done", "attachments": []}
```

Naming convention (the shipped plugins): `lucyd_plugin_<plugin_name>_<metric_name>`, e.g. `lucyd_plugin_elevenlabs_chars_total`. Metrics register in `prometheus_client`'s default registry, which `GET /metrics` exposes alongside the framework's own (catalogue: `metrics.py`).

`metrics.ENABLED` is the emission switch — `True` in a running daemon (`prometheus_client` is a required dependency), turned off by a test that imports a plugin module a second time, which would otherwise re-register its metric; guard every metric definition and use with it, as above. Don't re-count what the framework already records: calls wrapped in `run_plugin_op` are counted ([Retries](#plugin-errors-retries-and-health)), and `metrics.record_api_call(model, provider, usage, latency_ms)` adds an external API call to the shared API-call metrics.
