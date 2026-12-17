# Lucyd Architecture Diagrams

Mermaid pictures of the flows whose order and branching prose shows badly. Each diagram names the code it is drawn from, and the link under it leads to the section that owns the prose — the facts live there, not here.

The `talker:sender` envelope the diagrams use is defined in [Talkers and Senders](architecture.md#talkers-and-senders).

---

## 1. Message Lifecycle

Source: `api.py` (`HTTPApi.start` routes), `lucyd.py` (`LucydDaemon._message_loop`, `_drain_control_queue`, `_fail_item`), `pipeline.py` (`MessagePipeline.process_message`, `_finalize_response`), `tools/reminder.py` (at-jobs).

```mermaid
flowchart TD
    subgraph Bridges["Channel Bridges"]
        TG["Telegram bridge<br/>POST /api/v1/inbound/telegram"]
        EMAIL["Email bridge<br/>POST /api/v1/inbound/email"]
    end

    subgraph Operators["Operators"]
        AGENTCTL["agentctl + curl<br/>POST /api/v1/chat[/stream]<br/>sender=agentctl"]
    end

    subgraph Background["System / Agent / Cron"]
        CRON["a deployment's scheduled calls (cron)<br/>POST /api/v1/{index,compact,maintain,sessions/auto-reset}"]
        AT["at-jobs (remind_user / schedule_self_task)<br/>POST /api/v1/agent/action"]
        N8N["n8n / webhooks<br/>POST /api/v1/system/event"]
    end

    subgraph API["HTTP API — api.py"]
        CHAT["/chat — Future (operator)"]
        STREAM["/chat/stream — Future + stream_queue (SSE, operator)"]
        IN["/inbound/{telegram,email} — Future (user)"]
        SE["/system/event — 202 (system)"]
        AA["/agent/action — 202 (agent)"]
        RST["/sessions/reset — Future"]
        CMP["/compact — Future"]
        OPS["/maintain, /index, /sessions/auto-reset<br/>— run in the request (operations.*)"]
    end

    PQ["PriorityMessageQueue<br/>(user/operator before system/agent)"]
    CQ["control queue<br/>(drained before every queue read)"]

    subgraph Loop["lucyd._message_loop"]
        TYPE{"Item shape?"}
        IMMEDIATE["process_http_immediate<br/>(Future attached)"]
        QUEUED["Turn under the session lock<br/>(one item, one turn)"]
        RESET["_process_reset_item"]
        COMPACT["_handle_compact<br/>→ operations.handle_compact<br/>(diary turn with force_compact;<br/>compact_only when diary_prompt is empty)"]
        FAILITEM["_fail_item (per-item guard)<br/>the item that raised fails alone:<br/>its caller gets the failure,<br/>the loop takes the next item"]
    end

    subgraph Process["MessagePipeline.process_message"]
        RESOLVE["_resolve_session<br/>key = talker:sender<br/>publishes the session to the turn"]
        PREPROC["_run_preprocessors"]
        ATTACH["_process_attachments<br/>fit_image, extract_document_text"]
        SETUP["_turn_changes + _setup_session<br/>system prompt rendered on the session's<br/>first turn, else its changed lines;<br/>per-turn cues + user row"]
        BUILD["_build_context<br/>session.prompt_sent (stable + semi-stable<br/>+ dynamic tiers), _build_recall → turn note<br/>+ every tool, get_schemas_for_talker(talker) offered"]
        BUDGET["_ensure_context_budget<br/>(compact when the prompt > 80%:<br/>max of the last measurement and the estimate)"]
        RUN["_run_agentic"]
        ERR["_handle_agentic_error<br/>roll back the turn, resolve future with error<br/>(+ a friendly reply on a user turn),<br/>close an ephemeral session this event opened<br/>→ process_message returns False"]
        REFUSE["_refuse_before_loop<br/>resolve future with error<br/>(+ error_message on a user turn)<br/>→ process_message returns False"]
    end

    subgraph Finalize["_finalize_response"]
        PERSIST["_persist_response<br/>session.save_state → Postgres"]
        DELIVER{"_deliver_reply"}
        SYNC["Resolve HTTP future"]
        SILENT["talker ∈ system,agent → silent: true"]
        DISCARD["_discard_diary_turn<br/>(force_compact only)"]
        COMPACT_RUN["_run_compaction_if_needed"]
        AUTOCLOSE["_auto_close_if_ephemeral<br/>talker ∈ system,agent"]
    end

    WARM["_start_keep_warm<br/>(a user turn, when [behavior] cache_keep_warm_hours<br/>leaves room for a refresh)"]

    TG --> IN
    EMAIL --> IN
    TG & EMAIL -.->|"delivery failure, sender=error"| SE
    AGENTCTL --> CHAT & STREAM & RST
    CRON --> CMP & OPS
    AT --> AA
    N8N --> SE

    CHAT & STREAM & IN --> PQ
    SE & AA & CMP --> PQ
    RST --> CQ --> RESET
    PQ --> TYPE
    TYPE -->|"type=reset (fallback)"| RESET
    TYPE -->|"type=compact"| COMPACT
    TYPE -->|"has response_future"| IMMEDIATE
    TYPE -->|"queued (system/agent)"| QUEUED

    IMMEDIATE --> RESOLVE
    QUEUED --> RESOLVE
    COMPACT --> RESOLVE
    OPS -.->|"/maintain: system:maintenance turn,<br/>process_message called directly"| RESOLVE
    RESOLVE --> PREPROC --> ATTACH --> SETUP --> BUILD --> BUDGET --> RUN
    SETUP -.->|"ConsecutiveRoleError"| REFUSE
    BUDGET -.->|"still over budget after the<br/>emergency compaction: _roll_back_turn"| REFUSE
    Process -.->|"any other exception before the loop:<br/>_roll_back_before_loop, re-raised"| FAILITEM
    RUN -.->|"exception, or a first response<br/>with nothing in it (EmptyReply)"| ERR
    RUN --> PERSIST --> DELIVER
    DELIVER -->|"talker ∈ user,operator"| SYNC --> DISCARD
    DELIVER -->|"talker ∈ system,agent"| SILENT --> DISCARD
    DISCARD --> COMPACT_RUN --> AUTOCLOSE --> WARM
```

What the picture adds: the three entry routes (priority queue, control queue, in-request) side by side, the fixed order of `_finalize_response`, and where a failure ends: a loop failure in `_handle_agentic_error`, a refusal before the loop in `_refuse_before_loop`, and any other exception in the message loop's per-item guard, which fails that item alone.

Prose: [Message Flow](architecture.md#message-flow) · endpoints: [HTTP API](architecture.md#http-api)

---

## 2. Agentic Loop

Source: `pipeline.py` (`MessagePipeline._run_agentic`), `agentic.py` (`run_agentic_loop`, `run_single_shot`).

```mermaid
flowchart TD
    START["_run_agentic"]
    DISPATCH{"_single_shot?"}

    subgraph SingleShot["run_single_shot"]
        SS["format → call provider (no tools) → record cost<br/>→ raise ModelRefusal if declined → return"]
    end

    subgraph ToolUse["run_agentic_loop"]
        FORMAT["provider.format_messages<br/>(history + turn note)"]
        CALL["_call_provider_with_retry<br/>call → backoff on transient"]
        METER["metering.record → metering.costs"]
        DECLINED{"stop_reason<br/>== refusal?"}
        COST_CHECK{"Cost limit<br/>exceeded?"}
        STOP{"tool_calls<br/>present?"}
        NUDGE{"final_nudge:<br/>re-ask this reply?"}
        REASK["Append [system: …] row<br/>(at most twice, if a turn is left)"]
        TOOLS["Execute tool calls in parallel<br/>(not offered this turn → error result)<br/>ToolRegistry.execute(), truncation inside registry"]
        VOICE_END{"_ends_turn_on_its_note<br/>(a turn with an interim sink):<br/>every voice note ends_turn,<br/>rendered, no call failed?"}
        ADVISE["max_tokens: append the truncation note,<br/>one [system: …] notice row behind the tool results<br/>(Anthropic: a system message)"]
        GUARD["LoopGuard: one notice when an<br/>identical call repeats"]
        TURNS{"Turns<br/>remaining?"}
        UNANSWERED["_drop_unanswered_hints:<br/>pop the loop's trailing [system: …] rows;<br/>recorded_nothing = no row left behind the caller's"]
    end

    RETURN["Return LLMResponse<br/>text + attachments + usage + turns"]
    MAX_TURNS["Append stop message<br/>+ fallback text"]

    START --> DISPATCH
    DISPATCH -->|yes| SS --> RETURN
    DISPATCH -->|no| FORMAT --> CALL --> METER --> DECLINED
    DECLINED -->|"yes: raise ModelRefusal<br/>(the turn fails)"| REFUSED["_handle_agentic_error"]
    DECLINED -->|no| COST_CHECK
    COST_CHECK -->|"exceeded: cost_limited=True"| UNANSWERED
    COST_CHECK -->|ok| STOP
    STOP -->|"no tool_calls"| NUDGE
    STOP -->|"has tool_calls<br/>(whatever its stop_reason)"| TOOLS
    NUDGE -->|no| UNANSWERED
    NUDGE -->|yes| REASK --> FORMAT
    TOOLS --> VOICE_END
    VOICE_END -->|"yes (no truncation note):<br/>the reply is the note"| UNANSWERED
    VOICE_END -->|no| ADVISE --> GUARD --> TURNS
    TURNS -->|yes| FORMAT
    TURNS -->|exhausted| MAX_TURNS --> UNANSWERED
    UNANSWERED --> RETURN
```

What the picture adds: where each hint lands — the truncation note in a row behind the tool results, then the `LoopGuard` nudge, and the `final_nudge` re-ask on the way out, the one hint that buys a turn instead of riding the next one; that a voice note the model marked `ends_turn` ends the turn on it once rendered; and that every exit leaves through `_drop_unanswered_hints`, so no hint without a recorded answer is the session's last row.

Prose: [Message Flow](architecture.md#message-flow) · stop rule and loop guard: [Loop control and LoopGuard](architecture.md#loop-control-and-loopguard) · truncation, dispatch: [Tools](architecture.md#tools)

---

## 3. Context Building

Source: `pipeline.py` (`MessagePipeline._build_context`, `_render_prompt`, `_turn_changes`), `context.py` (`ContextBuilder.build`, `build_turn_note`, `trailer_for`, `_enforce_token_cap`), `session.py` (`Session.record_turn`).

```mermaid
flowchart TD
    START["_build_context"]
    SENT{"session.prompt_sent<br/>set?"}

    SKILLS["_render_prompt (also run by _turn_changes<br/>on the session's first turn):<br/>skill_loader.get_skills(always_on_skills_for(talker))<br/>+ build_index(always_on),<br/>if load_skill is registered"]

    subgraph Builder["ContextBuilder.build()"]
        subgraph Stable["Stable Tier (cached)"]
            PERSONA["[agent.context] stable files<br/>SOUL.md, AGENTS.md, etc."]
        end

        subgraph Semi["Semi-Stable Tier"]
            MEMORY_MD["[agent.context] semi_stable files<br/>e.g. MEMORY.md"]
            SKILLS_ON["Always-on skills<br/>(description + body)"]
            SKILLS_IDX["Skill index: the other skills<br/>(on-demand loading instructions)"]
        end

        subgraph Dynamic["Dynamic Tier (per session, no breakpoint)"]
            DYN_ITEMS["_build_dynamic:<br/>talker framing, sender,<br/>framework conventions,<br/>consolidation awareness,<br/>silent tokens"]
        end

        CAP{"max_system_tokens<br/>configured?"}
        ENFORCE["_enforce_token_cap<br/>trim dynamic → semi-stable<br/>stable never trimmed"]
    end

    STORE["session.prompt_sent = the render<br/>(sent as rendered on every later call)"]
    FORMAT["provider.format_system(blocks, cache_scope)"]

    RECALL["_build_recall<br/>facts, episodes, workspace search<br/>→ recall text (empty for non-user talkers)"]

    TRAILER["ContextBuilder.build_turn_note:<br/>image note + recall text<br/>+ held lines the message touches<br/>+ session sub-agent reports<br/>+ files changed since the agent saw them<br/>→ kept on the turn's row; Anthropic:<br/>turn-scoped system message per call,<br/>others: request trailer (trailer_for)"]

    subgraph Budget["Context budget report (max_context_tokens > 0)"]
        ESTIMATE["Estimate: system + history +<br/>tool defs = used tokens"]
        METRIC["CONTEXT_UTILIZATION.observe(used / max)"]
    end

    TOOL_GATE{"_single_shot?<br/>(single_shot strategy, or<br/>a model without tools)"}
    SCHEMAS["ctx.tools = registry.get_schemas()<br/>ctx.withheld = what get_schemas_for_talker(talker) leaves out<br/>(+ send_message on a user turn without an interim sink)"]
    NO_TOOLS["ctx.tools = empty"]
    RECORD["Session.record_turn<br/>note, tools, images, effort, withheld<br/>written on the turn's row"]

    START --> SENT
    SENT -->|yes| FORMAT
    SENT -->|"no: the first build<br/>after a compaction"| SKILLS --> Builder
    Stable --> CAP
    Semi --> CAP
    Dynamic --> CAP
    CAP -->|no cap| STORE
    CAP -->|cap set| ENFORCE --> STORE
    STORE --> FORMAT
    FORMAT --> RECALL --> TRAILER --> Budget --> TOOL_GATE
    TOOL_GATE -->|no| SCHEMAS --> RECORD
    TOOL_GATE -->|yes| NO_TOOLS --> RECORD
```

What the picture adds: the split between the system prompt, rendered once per session and sent as rendered (a file changed since the session saw it is told as its changed lines on the turn's row, `_turn_changes`), and the per-turn note (recall, image note, the held lines the user's message touches, the session's sub-agent reports, the files changed since the agent saw them) that is kept on the turn's own row and rides behind the history cache breakpoint, never in the system prompt; the tool list is chosen per talker, outside both.

Prose: [Context Building](architecture.md#context-building) · recall: [Memory](architecture.md#memory)

---

## 4. Per-Turn Recall

Source: `pipeline.py` (`MessagePipeline._build_recall`), `memory.py` (`recall`, `inject_recall`).

```mermaid
flowchart TD
    GUARD{"_build_recall<br/>talker == user?<br/>consolidation enabled?<br/>memory subsystem?"}
    SKIP["Return empty string"]

    subgraph Query["recall(query, before) — keyed to the user message"]
        FACTS["Stage 1: facts by meaning<br/>similar_facts on the message + the one before it<br/>in the same conversation (entity lookup without an embedder)"]
        EPISODES["Stage 2: keyword search<br/>search_episodes(keywords)"]
        VECTOR["Stage 3: workspace search<br/>memory_interface.search(query)<br/>FTS first, vector fallback"]
    end

    subgraph Budget["inject_recall"]
        SORT["Sort by priority DESC<br/>workspace search (35) > episodes (25) > facts (15)"]
        ITER["Add blocks until<br/>[memory.recall] max_dynamic_tokens exhausted;<br/>a block over budget is cut to its leading entries"]
        DROP["Cut and dropped sections noted<br/>in footer for agent"]
        FOOTER["Append footer:<br/>[Memory loaded: sections]"]
    end

    OUTPUT["Return the recall text<br/>→ ContextBuilder.build_turn_note<br/>(the turn's note, behind<br/>the history cache breakpoint)"]
    METRIC["MEMORY_OPS_TOTAL<br/>{operation: recall_triggered}<br/>(when the text is not empty)"]
    UNAVAILABLE["An exception: logged, and the note says<br/>recall is unavailable, use memory_search"]

    GUARD -->|"no: non-user talker,<br/>consolidation off,<br/>or no memory subsystem"| SKIP
    GUARD -->|yes| Query
    FACTS --> SORT
    EPISODES --> SORT
    VECTOR --> SORT
    SORT --> ITER --> FOOTER --> OUTPUT
    ITER -.->|over budget| DROP
    OUTPUT --> METRIC
    Query -.->|exception| UNAVAILABLE
```

What the picture adds: three sources merging into one priority-sorted budget.

Prose: [Recall](architecture.md#recall)

---

## 5. Provider Abstraction

Source: `agentic.py` (`_call_provider_with_retry`, `is_transient_error`), `providers/__init__.py` (`LLMProvider`, `create_provider`), `providers/key_pool.py` (`KeyPool.complete`), `lucyd.py` (`LucydDaemon._create_provider_for`).

```mermaid
flowchart TD
    subgraph Retry["_call_provider_with_retry (1 + api_retries attempts)"]
        COMPLETE["provider.complete()<br/>under asyncio.wait_for(timeout)"]
        METRICS["API_LATENCY, API_CALLS_TOTAL,<br/>TOKENS_TOTAL per call"]
        ERR{"is_transient_error?"}
        BACKOFF["Exponential backoff<br/>+ jitter"]
    end

    subgraph Providers["Implementations"]
        ANTHROPIC["AnthropicProvider<br/>SDK only<br/>prompt caching, extended thinking"]
        OPENAI["OpenAIProvider<br/>SDK only, Chat Completions<br/>think-block detection, slot affinity"]
        OPENAI_R["OpenAIResponsesProvider<br/>SDK only, Responses API<br/>reasoning items replayed"]
        MISTRAL["MistralProvider<br/>SDK only<br/>tool use, vision"]
        SMOKE["SmokeLocalProvider<br/>deterministic, no network"]
    end

    subgraph Pool["KeyPool — a section with pool_key_envs (anthropic only)"]
        KEYS["One AnthropicProvider per key, in order:<br/>the call goes to the first key not out"]
        OUT{"OutOfCredit?"}
        NEXT["Mark the key out (KeyState, key-pool.json),<br/>same call on the next key"]
    end

    RESP["LLMResponse<br/>text, tool_calls, stop_reason,<br/>usage, thinking, attachments, turns"]
    RAISE["raise → process_message<br/>→ _handle_agentic_error"]

    COMPLETE --> Providers
    COMPLETE -->|"pooled section"| KEYS --> OUT
    OUT -->|"yes, a key left"| NEXT --> OUT
    OUT -->|"no: the key's answer or error,<br/>as from any provider"| Providers
    OUT -->|"yes, no key left: the last<br/>denial raises (not transient)"| RAISE
    Providers -->|success| METRICS --> RESP
    Providers -->|"TimeoutError (no retry)"| RAISE
    Providers -->|"other error"| ERR
    ERR -->|"yes: 429, 5xx, connection<br/>+ attempts left"| BACKOFF --> COMPLETE
    ERR -->|"no: 400, 401, 403, 404, 422<br/>or attempts exhausted"| RAISE
```

What the picture adds: which failures retry and which raise. A transient error with attempts left backs off and repeats the call; a `TimeoutError` from `asyncio.wait_for`, a non-retryable error, or the last failed attempt raises into `process_message`, where `_handle_agentic_error` takes over ([diagram 1](#1-message-lifecycle)). A key pool handles a key that cannot pay (`OutOfCredit`) inside the one call, moving it to the next key; only when no key is left does the denial raise, and it is never retried.

Prose: [Providers](architecture.md#providers)

---

## 6. Session Persistence

Source: `session.py` (`SessionManager.get_or_create`, `close_session`, `roll_over`, `Session.load`), `pipeline.py` (`_finalize_response`, `_run_compaction_if_needed`), `operations.py` (`harvest_conversation`, `advance_consolidation_after_compaction`, `handle_session_reset`), `schema/*.sql`.

```mermaid
flowchart TD
    subgraph Routing["SessionManager.get_or_create"]
        LOOKUP{"Open session?<br/>(memory cache, else row<br/>with closed_at IS NULL)"}
        LOAD["Session.load()<br/>+ _validate_turn_structure<br/>+ repair_trailing_user_orphan<br/>+ still open? then cached"]
        NEW["Create UUID,<br/>insert sessions.sessions row,<br/>Session.append_event (type session)"]
    end

    subgraph Storage["Postgres tables (per mutation)"]
        S_SESS["sessions.sessions<br/>(id, contact, model, token totals,<br/>compaction_count, prompt_sent, prompt_seen,<br/>closed_at)"]
        S_MSG["sessions.messages<br/>(session_id, role, content::JSONB,<br/>ordinal, created_at)"]
        S_EVT["sessions.events — written by append_event<br/>(session_id, event_type, payload::JSONB,<br/>trace_id, created_at)"]
    end

    subgraph Finalize["_finalize_response"]
        PERSIST["_persist_response<br/>save_state — append new messages"]
        DELIVER["_deliver_reply"]
        DISCARD["_discard_diary_turn<br/>(force_compact only: drop the<br/>diary turn's own rows)"]
        COMPACT_CHECK{"force_compact OR<br/>input_tokens > threshold?<br/>(forced: skip when nothing was<br/>appended since the last compaction)"}
        CONSOLIDATE["operations.harvest_conversation<br/>agent harvests facts + episode"]
        COMPACT["_compact_session<br/>LLM summarizes oldest messages,<br/>replace_all_messages, prompt_sent cleared<br/>(rendered again on the next build)"]
        ADVANCE["operations.advance_consolidation_after_compaction<br/>(re-point the consolidation watermark<br/>at the rewritten list)"]
        AUTOCLOSE{"talker ∈<br/>system, agent?<br/>+ new session?"}
    end

    subgraph Close["close_session"]
        POP["Remove from in-memory cache"]
        LOADCB["Not cached: Session.load()<br/>for the callbacks"]
        MARK["UPDATE sessions.sessions<br/>SET closed_at = now(),<br/>prompt_sent = prompt_seen = NULL"]
        CALLBACKS["Fire on_close callbacks<br/>(MessagePipeline._end_keep_warm;<br/>_consolidate_on_close → harvest_conversation)"]
        POP2["Remove from cache again<br/>(a concurrent get_or_create<br/>may have re-cached it)"]
    end

    ROLL["SessionManager.roll_over<br/>(weekly reset, handle_session_reset):<br/>close_session, then a new session holding<br/>the closed one's rows after its compaction rows"]

    LOOKUP -->|yes| LOAD
    LOOKUP -->|no| NEW
    LOAD -.->|"closed meanwhile"| NEW
    LOAD --> Storage
    NEW --> Storage
    Storage --> PERSIST --> DELIVER --> DISCARD --> COMPACT_CHECK
    COMPACT_CHECK -->|"yes + consolidation enabled"| CONSOLIDATE
    CONSOLIDATE -->|ok_to_compact| COMPACT
    CONSOLIDATE -->|"harvest turn failed: skip compaction"| AUTOCLOSE
    COMPACT_CHECK -->|"yes + consolidation disabled"| COMPACT
    COMPACT -->|"harvested + rewritten"| ADVANCE --> AUTOCLOSE
    COMPACT --> AUTOCLOSE
    COMPACT_CHECK -->|no| AUTOCLOSE
    AUTOCLOSE -->|"yes + not preexisting"| Close
    ROLL --> Close
    POP --> LOADCB --> MARK --> CALLBACKS --> POP2
```

What the picture adds: the compaction branches — with consolidation on, the agent's harvest must succeed first or the compaction is skipped, so no unharvested message is summarized away; with it off, compaction runs straight — and that `close_session` marks the row closed before the harvest callbacks run; the weekly reset's `roll_over` closes the same way and opens the successor on the closed session's rows after its compaction rows, leaving the summary behind.

Prose: [Sessions and Compaction](architecture.md#sessions-and-compaction)

---

## 7. Tool System

Source: `lucyd.py` (`LucydDaemon._init_tools`, `_TOOL_MODULES`), `tools/__init__.py` (`ToolRegistry.execute`, `_coerce_arguments`, `_smart_truncate`), `agentic.py` (`run_agentic_loop`, the offered-tools gate).

```mermaid
flowchart TD
    subgraph Startup["_init_tools"]
        REGISTRY["Create ToolRegistry<br/>truncation_limit + max_result_tokens<br/>(lowered to 25% of max_context_tokens;<br/>a turn reads it sized_for its model)"]
        DEPS["Build dependency dict<br/>config, provider, session_mgr,<br/>memory, pool, metering, ..."]

        subgraph Builtin["Built-in modules (LucydDaemon._TOOL_MODULES)"]
            IMPORT_B["importlib.import_module<br/>names read off the module's TOOLS"]
            SKIP_MOD{"Any of the module's tools<br/>in [tools] enabled?"}
            SKIP_B["nothing registered"]
            CONF_B["configure(**deps) via inspect"]
            REG_B["Register each tool<br/>if name in enabled"]
        end

        subgraph Plugins["plugins.d/*.py scan"]
            IMPORT_P["importlib.util.spec_from_file_location<br/>(load error → plugin skipped)"]
            HAS_EXPORTS{"Has TOOLS or<br/>PREPROCESSORS?"}
            SKIP_P["plugin skipped"]
            CONF_P["configure(**deps) via inspect<br/>(always called)"]
            UNCONF{"Declared itself<br/>unconfigured?"}
            SKIP_U["tools + non-critical preprocessors<br/>not registered; critical ones held back"]
            REG_T["Register TOOLS<br/>if name in enabled<br/>(name taken → refused + WARNING;<br/>invalid talkers gate → refused + ERROR)"]
            REG_PP["Register PREPROCESSORS<br/>(name taken → refused + WARNING)"]
        end

        FALLBACK["After the scan: each held-back critical<br/>preprocessor registers if no configured plugin<br/>took its name (WARNING; answers with fallback_text)"]
        MISSING["Enabled names that registered<br/>nothing → one WARNING"]
    end

    subgraph Runtime["ToolRegistry.execute()"]
        CALL["Tool call from LLM<br/>(offered this turn — run_agentic_loop)"]
        LOOKUP{"In registry?"}
        NOT_FOUND["Error: tool not available<br/>+ list available tools"]
        COERCE["_coerce_arguments<br/>(schema types)"]
        DISPATCH{"async?"}
        AWAIT["await func(**args)"]
        SYNC["func(**args)"]
        TRUNC["_smart_truncate<br/>per-tool max_output or registry default<br/>token budget may tighten limit"]
        RESULT["{text, attachments}"]
        TYPE_ERR["Error: Invalid arguments"]
        PLUGIN_ERR["PluginError → its message if user_safe,<br/>else 'unavailable right now'"]
        EXEC_ERR["Error: Tool failed"]
    end

    REGISTRY --> DEPS
    DEPS --> IMPORT_B --> SKIP_MOD
    SKIP_MOD -->|no| SKIP_B
    SKIP_MOD -->|yes| CONF_B --> REG_B
    DEPS --> IMPORT_P --> HAS_EXPORTS
    HAS_EXPORTS -->|no| SKIP_P
    HAS_EXPORTS -->|yes| CONF_P --> UNCONF
    UNCONF -->|yes| SKIP_U --> FALLBACK
    REG_PP --> FALLBACK
    UNCONF -->|no| REG_T --> REG_PP
    REG_B & REG_T --> MISSING

    CALL --> LOOKUP
    LOOKUP -->|no| NOT_FOUND
    LOOKUP -->|yes| COERCE --> DISPATCH
    COERCE -.->|ValueError| TYPE_ERR
    DISPATCH -->|async| AWAIT --> TRUNC
    DISPATCH -->|sync| SYNC --> TRUNC
    TRUNC --> RESULT
    AWAIT & SYNC -.->|PluginError| PLUGIN_ERR
    AWAIT & SYNC -.->|TypeError| TYPE_ERR
    AWAIT & SYNC -.->|Exception| EXEC_ERR
```

What the picture adds: the two registration paths — every built-in module is imported so its own `TOOLS` says which names it provides, and is then configured only when one of them is in `[tools] enabled`, while a plugin exporting `TOOLS` or `PREPROCESSORS` is configured regardless and only its tool registrations are filtered; a plugin that declared itself unconfigured registers no tool and no non-critical preprocessor, while its critical preprocessors register after the scan under any name no configured plugin took, so their input gets the fallback text; a name already registered is refused with a warning (the first registration wins, built-ins before plugins). Whatever `[tools] enabled` named and nothing registered is reported in one warning at the end — and the error each runtime failure turns into.

Prose: [Tools](architecture.md#tools) · plugin contract: [Tool Plugins](plugins.md#tool-plugins)

---

## 8. HTTP Core + Bridge Pattern

Source: `api.py` (`HTTPApi._auth_middleware`, `_rate_middleware`, `start`, `begin_shutdown`, `_handle_user_inbound`, `_fallback_to_bridge`), `bridge_client.py` (`send_to_user`), `tools/send_message.py`, `pipeline.py` (`_InterimSink`), `channels/telegram.py`, `channels/email_bridge.py`, `channels/bridge_outbound_server.py`, `exit_filter.py`.

```mermaid
flowchart TD
    subgraph Bridge["Bridge process — channels/telegram.py, channels/email_bridge.py"]
        POLL["Poll loop<br/>(Telegram getUpdates / IMAP)"]
        LISTEN["POST /send listener on 127.0.0.1<br/>(build_outbound_app, port from BRIDGE_LIMITS)"]
        EXIT["Telegram bridge only: every text, caption<br/>and file name through exit_filter.clear<br/>([bridges] exit_socket; unset: sent as written)"]
    end

    REQ["Inbound HTTP request"]

    subgraph Middleware["api.py middleware"]
        AUTH{"_auth_middleware"}
        RATE{"_rate_middleware<br/>(per client IP)"}
        RATE_RO["status_rate_limit / rate_window<br/>(read-only endpoints)"]
        RATE_RW["rate_limit / rate_window<br/>(all other endpoints)"]
    end

    subgraph Handlers["Route handlers"]
        SYNC["/chat[/stream], /inbound/{telegram,email}<br/>— Future / SSE Queue"]
        ASYNC["/system/event, /agent/action — 202"]
        OUT["/outbound/send"]
        INVOKE["/tool/invoke<br/>(loopback + X-Tool-Cap nonce)"]
        MGMT["management endpoints<br/>status, sessions, cost, plugins, …"]
    end

    PQ["PriorityMessageQueue"]
    REG["ToolRegistry.execute"]
    SENDMSG["send_message tool<br/>(agent turns: proactive path;<br/>a live user turn: the pipeline's _InterimSink)"]
    FALLBACK["_fallback_to_bridge<br/>(inbound reply after the bridge disconnected,<br/>or of a turn answered 202)"]
    BRIDGE["bridge_client.send_to_user<br/>([bridges] primary)"]
    APPEND["SessionManager.append_outbound_to_user<br/>→ user session"]

    POLL -->|"POST /api/v1/inbound/{telegram,email}"| REQ
    POLL -.->|"delivery failed:<br/>POST /api/v1/system/event, sender=error"| REQ
    REQ --> AUTH
    AUTH -->|"/status, /metrics, /tool/invoke<br/>(exempt)"| RATE
    AUTH -->|"localhost<br/>(trust_localhost)"| RATE
    AUTH -->|"valid bearer token<br/>(hmac.compare_digest)"| RATE
    AUTH -->|"POST /agent/action with a valid<br/>at-job X-Lucyd-Job-Sig"| RATE
    AUTH -->|"no token configured / invalid"| REJECT["503 / 401"]
    RATE -->|"/tool/invoke (not limited)"| INVOKE
    RATE -->|read-only| RATE_RO
    RATE -->|other| RATE_RW
    RATE_RO & RATE_RW -->|ok| Handlers
    RATE_RO & RATE_RW -->|exceeded| REJECT429["429"]
    SYNC --> PQ
    SYNC -.->|"reply in the response body"| POLL
    SYNC -.->|"inbound past agent_timeout, or deliver=bridge:<br/>202, the reply follows when the turn ends"| FALLBACK
    Handlers -.->|"draining (begin_shutdown): every POST<br/>that queues work or starts an operation"| REJECT
    ASYNC --> PQ
    INVOKE --> REG
    OUT & SENDMSG & FALLBACK --> BRIDGE
    BRIDGE -->|"POST /send, bearer token"| LISTEN
    POLL & LISTEN --> EXIT
    OUT & SENDMSG -.->|"after delivery<br/>(send_message: agent turns)"| APPEND
```

What the picture adds: the middleware chain — auth before the rate limiter, each with its own exemptions — and both directions of a bridge: inbound requests whose reply returns in the response body (or, for a turn answered 202, through `/send` when it ends), and every proactive path funnelling through `send_to_user` to the bridge's `/send` listener; on Telegram every text the bridge sends passes the exit filter when one is configured.

Prose: [HTTP API](architecture.md#http-api) (auth and rate limits: the middleware in `api.py`) · [Channel Bridges](plugins.md#channel-bridges) · [Outbound Delivery](architecture.md#outbound-delivery)

---

## 9. Data Directory Layout

Source: `config.py` (`Config._resolve_data_dir_paths`), `maintain_state.py`, `providers/key_pool.py` (`KeyState`), `pipeline.py` (`MessagePipeline._warm_path`, `_DIARY_REFRESHED_FILE`), `diary_index.py`.

```mermaid
flowchart LR
    subgraph DataDir["$DATA_DIR (the resolved data_dir)"]
        PID["lucyd.pid"]
        DOWNLOADS["downloads/<br/>HTTP attachments: files >24h swept at startup,<br/>all files deleted when the HTTP API stops<br/>(downloads/telegram/: Telegram bridge)"]
        LOGS["logs/lucyd.log<br/>+ rotated backups"]
        MAINTAIN["maintain/<br/>state.json, snapshots/,<br/>user-watermark.json, self-writes.json,<br/>twin-walk.json, held/,<br/>held-neighbours.json, gone-paths-asked.json"]
        KEYPOOL["key-pool.json (pooled keys out of credit),<br/>key-signed/ (the thinking each pooled key signed)"]
        KEEPWARM["keep-warm.json<br/>(the keep-warm a restart resumes)"]
    end

    subgraph Workspace["$WORKSPACE ([agent] workspace)"]
        PERSONA["SOUL.md, AGENTS.md, IDENTITY.md, USER.md<br/>[agent.context] stable (example values)"]
        MEMORY_MD["MEMORY.md<br/>[agent.context] semi_stable (example value);<br/>its Rolling Diary Index pruned nightly<br/>([behavior.compaction] diary_index_days)"]
        MEMORY_DIR["memory/YYYY-MM-DD.md<br/>daily logs: [behavior.compaction] diary_dir<br/>(example value; auto-reset gate), indexed per<br/>[memory.indexer] include_patterns"]
        SKILLS["skills/<br/>loadable skill files"]
        FRAMEWORK["TOOLS.md (generated at startup<br/>and after each skills rescan),<br/>MAINTAIN.md (read by /maintain),<br/>LEDGER.md (ask-ledger named in the /maintain brief),<br/>CONTEXT.md (its held lines go in the turn note)"]
    end

    PG["PostgreSQL (asyncpg)<br/>schemas: sessions, knowledge, search, metering"]
```

What the picture adds: the default layout under `$DATA_DIR`, before any path key or variable moves a piece of it. The workspace and PostgreSQL are configured on their own and never derive from `$DATA_DIR`.

Prose: data dir resolution: [`[paths]`](configuration.md#paths) · workspace files: [Workspace and Skills](architecture.md#workspace-and-skills) · database: [Memory](architecture.md#memory)

---

## 10. Startup Sequence

Source: `lucyd.py` (`main`, `LucydDaemon.run`, `_finish_api_operations`), `tools/reminder.py` (`resign_spooled_jobs`), `pipeline.py` (`resume_keep_warm`, `stop_keep_warm`).

```mermaid
flowchart TD
    MAIN["main()<br/>argparse -c/--config<br/>load_config() → LucydDaemon<br/>asyncio.run(daemon.run())"]

    subgraph Startup["run() — startup"]
        LOG["_setup_logging"]
        HARDEN["set_non_dumpable<br/>(before any child can spawn)"]
        REQUIRE_DB["require_database_url()<br/>fatal ConfigError if the DSN is<br/>unconfigured or its variable is empty"]
        DATADIR["Validate data_dir<br/>mkdir + writable check"]
        PID["_acquire_pid_file"]
        DB["create asyncpg pool +<br/>ensure_schema (forward-only migrations)"]
        PROVIDER["_init_provider<br/>KeyState (key-pool.json), create primary provider<br/>(a KeyPool when pool_key_envs is set),<br/>determine single_shot vs agentic"]
        SESSION["_init_sessions<br/>SessionManager(pool)"]
        SKILLS["_init_skills<br/>SkillLoader.scan()"]
        CONTEXT["_init_context<br/>ContextBuilder"]
        METER["_init_metering<br/>MeteringDB(pool)"]
        CONV["_init_conversion<br/>(if [conversion] api_url or static_rate != 1)"]
        TOOLS["_init_tools<br/>built-in tools + plugins.d/<br/>tools + preprocessors"]
        RESIGN["resign_spooled_jobs<br/>(re-sign spooled at-jobs under the current token;<br/>a failure is logged)"]
        TOOLS_MD["_write_tools_md<br/>(generate workspace/TOOLS.md when changed)"]
        PERSONA["_validate_persona_budget<br/>(warn > 50%, error > 80% of context)"]
        PIPE["MessagePipeline()<br/>(registers _end_keep_warm on close)"]
        WARM["pipeline.resume_keep_warm<br/>(keep-warm.json)"]
        MEDIA["_sweep_expired_media<br/>delete downloads > 24h"]
        CONSOL["Register on_close callback<br/>_consolidate_on_close<br/>(if consolidation enabled)"]
        HTTP["Create HTTPApi<br/>inject queue, callbacks, config"]
        SIGNALS["_setup_signals<br/>SIGUSR1 (skill rescan + TOOLS.md),<br/>SIGTERM/INT (drain, then stop)"]
        HTTP_START["HTTPApi.start()"]
    end

    RUN["_message_loop()<br/>blocks until shutdown"]

    subgraph Shutdown["run() — shutdown"]
        DRAIN["sentinel: _finish_api_operations<br/>(wait for the API's in-request operations;<br/>a second signal stops the wait)"]
        STOP_HTTP["_http_api.stop() (5s timeout)"]
        STOP_WARM["finally: pipeline.stop_keep_warm"]
        PERSIST["_save_sessions_and_close_pool<br/>save_state per loaded session (NOT close_session),<br/>close_pool; one 10s deadline, then terminate"]
        CLOSE_DB["close the outbound httpx client<br/>and the FX converter's client"]
        RELEASE["_release_pid_file"]
    end

    MAIN --> LOG --> HARDEN --> REQUIRE_DB --> DATADIR --> PID --> DB
    DB --> PROVIDER --> SESSION --> SKILLS --> CONTEXT --> METER --> CONV --> TOOLS
    TOOLS --> RESIGN --> TOOLS_MD --> PERSONA --> PIPE --> WARM --> MEDIA --> CONSOL --> HTTP --> SIGNALS --> HTTP_START --> RUN
    RUN -->|"shutdown sentinel reached"| DRAIN --> STOP_HTTP
    RUN -->|"running=False (a second signal,<br/>or no room for the sentinel)"| STOP_HTTP
    RUN -->|exception| STOP_WARM
    STOP_HTTP --> STOP_WARM --> PERSIST --> CLOSE_DB --> RELEASE
```

What the picture adds: the init order is the dependency order — the pool first, `_init_tools` after every object it injects, the HTTP API last, with the signal handlers registered between creating and starting it because the stop handler switches it to draining — and the exits from `_message_loop` into shutdown: the sentinel after every accepted item (then the API's in-request operations), `running=False`, or an exception.

Prose: [Daemon State Architecture](architecture.md#daemon-state-architecture) · the scheduled calls a deployment adds: [Autonomous Operations](architecture.md#autonomous-operations)
