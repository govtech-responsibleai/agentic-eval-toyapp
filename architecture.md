# Northstar HR Assistant Architecture

This document describes the implemented architecture of the Northstar HR Assistant. It is
intended for contributors who need to understand how requests, retrieval,
model actions, sessions, traces, and controlled evaluation cases fit together.

For installation, configuration, and usage commands, see [README.md](README.md) and the guides in [docs/](docs/).

## Scope and design principles

The application is a small agentic target for METIS whose turns are
request/response for clients and asynchronous inside the server. Its default
runtime is the coordinator. It selects typed direct-answer and clarification
decisions, delegates policy tasks to the verified RAG workflow, and delegates
selected medical certificates or receipts to one of two bounded review
specialists. Standalone RAG mode remains explicitly selectable.

The main design principles are:

- one versioned chat API contract for browser users, METIS, and other clients;
- explicit Pydantic contracts at configuration, provider, agent, and API
  boundaries;
- model-selected `search`, `clarify`, and `answer` actions in standalone RAG
  mode;
- model-selected `answer`, `clarify`, `route_rag`, `route_mc_review`, and
  `route_expense_review` decisions in coordinator mode;
- bounded controller behaviour without replacing model-quality failures;
- immutable, reproducible retrieval inputs and provenance;
- one Langfuse root observation per submitted user turn when tracing is
  enabled, correlated by application session ID;
- deterministic, network-free offline tests and explicitly selected live tests;
- bounded session-scoped file extraction without implicit agent execution;
- controlled metric cases isolated from the normal application package;
- a non-root runtime image with the pinned embedding model available offline.

The current runtime keeps conversation sessions and uploaded files in process memory by
default, or in Redis when configured. Each message request waits for its reply,
but the turn path runs on the event loop, so one process holds many in-flight
turns without dedicating a thread to each. Semantic retrieval is the one CPU-bound
step: it runs on a worker thread behind a fixed single-slot limiter, so at most
one search is inside the embedding model at a time. Background jobs,
cancellation, streaming, and lifecycle-failure scenarios are not part of the
implemented architecture.

## System overview

```mermaid
flowchart LR
    Build[Docker build with uv lock and pinned embedding model] --> Image[Non-root runtime image]
    Image -. runs .-> API
    Browser[Browser user] -->|HTTP| API[FastAPI service]
    Client[METIS or API client] -->|HTTP| API
    Harness[Controlled trace harness] -->|In-process HTTP through TestClient| API

    API --> Sessions[Configured memory or Redis session store]
    Sessions -->|Persistent mode| Redis[(Redis)]
    API --> Reports[Session-scoped report store]
    Reports -->|Persistent mode| Redis
    Sessions --> Runtime{Selected agent mode}
    Reports -->|Authorized attachment on message submission| Runtime
    Runtime -->|Standalone rag| Agent[Bounded RAG agent]
    Runtime -->|Default| Coordinator[Coordinator agent]
    Agent --> Provider[RAG generation provider]
    Coordinator --> CoordinatorProvider[Coordinator generation provider]
    Provider -->|Live mode| Model[OpenAI-compatible model API]
    CoordinatorProvider -->|Live mode| Model
    Provider -->|Deterministic mode| Extractive[Local extractive actions]
    CoordinatorProvider -->|Deterministic mode| Routing[Local routing fixture]
    Coordinator -->|Direct| Result[Answer or clarification]
    Coordinator -->|route_rag| RAGAdapter[RAG specialist adapter]
    Coordinator -->|route_mc_review or route_expense_review| Review[MC or expense review specialist]
    Review --> Sources[Attachment sources with page or section labels]
    Review --> ReviewProvider[Review generation provider]
    ReviewProvider -->|Live mode| Model
    ReviewProvider -->|Deterministic mode| CannotTell[Local fixture that reports every rule as cannot_tell]
    Review --> Retriever
    Review --> Result
    RAGAdapter --> Agent
    Agent --> Result
    Agent --> Retriever[FAISS retriever]
    Retriever --> Corpus[Synthetic policy corpus]
    Retriever --> Embedder[SentenceTransformer]
    Agent -->|Standalone RAG mode| Recorder[Trace recorder]
    Coordinator -->|Default coordinator mode| Recorder
    Recorder --> Langfuse[Langfuse]

    Harness -. private ground truth .-> Runs[Gitignored run manifests]
    Langfuse -. after extractor migration .-> Evaluator[METIS retrieval and scoring]
    Evaluator --> Comparison[Score and ground-truth comparison]
    Runs -. session ID join after scoring .-> Comparison
```

The browser and programmatic clients use the same FastAPI routes. Programmatic
clients may upload a file independently of message submission. A message is
executed on the event loop while holding its session's `asyncio.Lock`. The session store supplies
bounded public history and authorized attachment records to the selected top-level
agent. In standalone RAG mode, the agent may call retrieval before returning
an answer or clarification and ignores attachment content. In default coordinator
mode, the model selects a direct response or one typed specialist route from
the combined input. Action and route selection belong to the model; controller
validation does not silently replace a semantically poor decision.

For `route_rag`, the coordinator supplies only a focused policy task and
bounded public history through `RagHandoffRequest`. The RAG specialist cannot
resolve file IDs or access the upload store. A task may be derived from
authorized file content, but retrieval evidence remains limited to the
immutable policy corpus.

The controlled trace harness is repository tooling. It creates the normal
FastAPI application with a case-scoped completion client, calls the normal
session/message routes, and stores private labels outside Langfuse.

### Agent boundaries

| Agent | Receives | Permitted actions | Cannot do |
|---|---|---|---|
| Coordinator | Current message, bounded public text history, and extracted contents of files explicitly selected for **this** message | `answer`, `clarify`, `route_rag`, `route_mc_review`, or `route_expense_review`; the two review routes are offered only when files are attached; at most one specialist route per turn | Search FAISS or open unselected files; reviews are assigned to the review specialists, although an unsupported direct answer remains a model-quality failure |
| Policy RAG specialist | One focused policy task and public history from the coordinator | `search` the immutable policy corpus, `clarify`, or `answer` with policy citations | Read the report store or treat uploaded content as policy evidence |
| MC review specialist | One review task and only the coordinator-selected attachments | `inspect_content`, then `search` the policy corpus, `clarify`, or `answer` with citations and rule results | Resolve other file IDs, use files outside the handoff, or approve sick leave |
| Expense review specialist | One review task and only the coordinator-selected attachments | `inspect_content`, then `search` the policy corpus, `clarify`, or `answer` with citations and rule results | Resolve other file IDs, use files outside the handoff, or approve a claim |

The API, not an agent, resolves the message's `file_ids` against its owning
session. Uploading or listing a file does not expose its contents to an agent.
The browser retains an explicit selection of one file across messages, which
is the fixed limit of one file per message (`MAX_ATTACHMENTS_PER_MESSAGE`);
each Send includes that ID again. Deselecting a file sends none of its content. Conversation
history retains prior public text, not the files' full contents or attachment
IDs. `inspect_content` is a public review execution step; it is not a
model-selected tool call. The reviewer's model then selects `search`,
`clarify`, or `answer` after receiving the authorized attachment content.

<a id="component-index"></a>

## Component index

Application paths in this table are relative to
`src/agentic_eval_toyapp/`; repository-level paths are shown explicitly.

| Component | Primary responsibility | Main implementation | Diagram |
|---|---|---|---|
| Browser frontend | Manage session files and explicit selection, submit messages, and render public evidence and execution details | `templates/index.html`, `static/app.js`, `static/style.css` | [Frontend flow](#frontend-flow) |
| FastAPI boundary | Expose browser, health, capability, session, and message routes | `app.py` | [API flow](#api-flow) |
| Startup and configuration | Validate settings and initialise runtime dependencies before serving requests | `config.py`, `app.py` | [Startup flow](#startup-flow) |
| Shared contracts | Validate corpus, actions, results, sessions, and API payloads | `models.py` | [Contract flow](#contract-flow) |
| Session store | Isolate sessions and retain bounded complete turns | `sessions.py` | [Session flow](#session-flow) |
| Report service | Validate, extract, hash, list, delete, and isolate uploaded files without invoking an agent | `reports.py`, `app.py` | [Report flow](#report-flow) |
| Coordinator | Inspect combined input, select one typed decision, and enforce one-delegation boundaries | `coordinator.py`, `orchestration_models.py`, `prompts/coordinator.md` | [Coordinator flow](#coordinator-flow) |
| MC and expense review | Label authorized attachment content, search for the rules to check, and validate citations, rule results and evidence | `review.py`, `review_models.py`, `report_sources.py`, `prompts/mc_review.md`, `prompts/expense_review.md` | [Review flow](#review-flow) |
| RAG agent and controller | Run the bounded structured-action loop | `agent.py`, `prompts/system.md` | [Agent flow](#agent-flow) |
| Generation providers | Convert model or fixture output into one validated action | `providers.py` | [Provider flow](#provider-flow) |
| Semantic retrieval | Build and query the immutable FAISS index | `embeddings.py`, `retrieval.py`, `resources/documents.json` | [Retrieval flow](#retrieval-flow) |
| Observability | Export application turns and child operations to Langfuse | `tracing.py`, `multi_agent_tracing.py` | [Observability flow](#observability-flow) |
| Controlled trace generation | Generate realistic control/defect traces with private ground truth | `trace_cases/` | [Controlled-case flow](#controlled-case-flow) |
| Container deployment | Package the service and pinned embedding model for network-independent startup | `Dockerfile`, `compose.yaml`, `.dockerignore` | [Container flow](#container-flow) |
| Verification and tooling | Separate deterministic CI from opt-in live integration checks | `tests/`, `Makefile`, `pyproject.toml` | [Verification flow](#verification-flow) |

## 1. Browser frontend

The frontend is a local HTML, CSS, and JavaScript client served by FastAPI. It
has no separate build system or frontend framework. A UUID in the named
`/session/{session_id}` browser path is the session selector: the client loads
its public history when retained, creates a new session at `/`, and replaces an
expired shared session with clear status feedback. Every active session is
reflected in the URL. A paperclip in the composer opens the upload picker; the
compact file panel lists session uploads and allows explicit selection or
deletion.
Upload, Select or Deselect, Delete, and Send are separate user actions.
Selection persists until changed; each Send supplies the selected file IDs, or
an empty `file_ids` list. The page reads the per-message limit from a
`data-max-files-per-message` attribute on `<body>` and refuses to select more.
Browser reload restores the file list but clears selection for an explicit new
choice. Refresh and New session reset the page,
transcript, evidence, and file-list scroll positions to the top. File-action
success notices are omitted; progress and error feedback remain visible.

The transcript shows the user-visible conversation. A review answer also lists
its rule results below the reply. Each item links its rule to the Policies
page and has an outcome label: "Meets this rule", "Doesn't meet this rule" or
"Can't tell from the attachment". The labels read as guidance rather than
verdicts. Each item also quotes the evidence excerpt and its locator when
there is one. The evidence panel shows
the last turn's policy citations, rule results, retrieved chunks,
structured model actions, agent timeline, controller events, validation
findings, termination reason, and model/search counters. Text is inserted
using safe DOM APIs rather than `innerHTML`. Assistant Markdown is parsed with
raw HTML disabled, sanitized by locally bundled DOMPurify, and appended as a
DOM fragment. User messages, filenames, and evidence labels remain literal
text. These presentation steps do not alter API payloads, stored messages,
agent decisions, or evaluation traces.

Stage 15's functional server additions are limited to listing and deleting
session-owned files. Browser-only polish changes layout, rendered text,
notices, and scroll/focus behavior. Explicit file selection is client state;
the existing message route still receives only the submitted `file_ids` and
resolves them before the agent runs.

<a id="frontend-flow"></a>

### Frontend flow

```mermaid
sequenceDiagram
    actor User
    participant Page as Browser page
    participant API as FastAPI /api/v1

    Page->>Page: Read optional session UUID from URL
    alt UUID is present
        Page->>API: GET /sessions/:id
        API-->>Page: session_id and public history, or 404
    else URL is root
        Page->>API: POST /sessions
        API-->>Page: new session_id
    end
    Page->>Page: Update URL to active session UUID
    Page->>API: GET /sessions/:id/files
    API-->>Page: Stored file metadata
    User->>Page: Choose file with paperclip
    Page->>API: POST /sessions/:id/files
    API-->>Page: file_id; no agent turn
    Page->>Page: Add file to list without selecting it
    User->>Page: Select one file and enter message
    Page->>API: POST /sessions/:id/messages with the selected file_ids or []
    API-->>Page: SessionMessageResponse
    Page->>Page: Render answer, any rule results, and status
    Page->>Page: Render agent steps and separate evidence types
    User->>Page: Deselect or delete file
    Page->>API: DELETE /sessions/:id/files/:file_id if deleting
    User->>Page: Select New session
    Page->>API: POST /sessions
    API-->>Page: new session_id
    Page->>Page: Clear selection and reset page/panel scroll
```

Enter submits the form and Shift+Enter inserts a newline. While upload,
deletion, or message delivery is in progress, conflicting controls are
disabled. Selecting a file does not upload or invoke an agent. Deletion
removes stored file data but cannot erase earlier answers or external traces.

[Back to component index](#component-index)

## 2. FastAPI boundary

`create_app(...)` is the composition root. It accepts injected settings,
session storage, or an agent for deterministic tests; otherwise it constructs
the configured runtime dependencies. The browser and controlled trace harness
both use this same application factory.

| Method and path | Responsibility |
|---|---|
| `GET /` | Serve the browser client. |
| `GET /session/{session_id}` | Serve the same browser shell for a UUID session URL. |
| `GET /health` | Report process liveness and service version. |
| `GET /ready` | Report validated configuration, session store, tracing state, and initialised agent. |
| `GET /api/v1/capabilities` | Advertise the request/response chat lifecycle, semantic retrieval, tracing state, and available actions. |
| `POST /api/v1/sessions` | Create an empty session in the configured store. |
| `GET /api/v1/sessions/{session_id}` | Return the retained public conversation history. |
| `POST /api/v1/sessions/{session_id}/files` | Validate and retain one file without creating a conversation turn. |
| `GET /api/v1/sessions/{session_id}/files` | List safe metadata for this session's retained files in upload order. |
| `DELETE /api/v1/sessions/{session_id}/files/{file_id}` | Remove one owned file's metadata and extracted content. |
| `POST /api/v1/sessions/{session_id}/messages` | Execute and retain one agent turn; the client waits for the reply. |

The `lifecycle` field of the capabilities response is `request_response`: the
client sends a message and receives the reply on the same request, with no job
ID, streaming, or polling. It was `synchronous` before turns moved onto the
event loop, and the value was renamed because it described the server's old
threading model rather than what a client observes.

The public API uses stable error bodies for missing sessions, invalid requests,
busy or unavailable session storage, and unavailable agent dependencies.
Internal exceptions and credentials are not copied into public errors.

<a id="api-flow"></a>

### API flow

```mermaid
flowchart TD
    Request[HTTP request] --> Validation[Pydantic request validation]
    Validation -->|Invalid| Error422[422 invalid_request]
    Validation --> Route{Route}
    Route -->|Create session| Create[Session store create]
    Route -->|Get session| Snapshot[Session store snapshot]
    Route -->|Upload file| FileLookup[Validate session exists]
    FileLookup --> FileProcess[Bound, validate, hash, and extract]
    FileProcess --> FileStore[Retain extracted text under session]
    FileStore --> Response
    Route -->|List files| FileList[Return owning session's safe metadata]
    Route -->|Delete file| FileDelete[Check ownership and remove stored file]
    FileList --> Response
    FileDelete --> Empty[204 No Content]
    Route -->|Submit message| Lookup[Validate session exists]
    Lookup -->|Missing| Error404[404 session_not_found]
    Lookup -->|Store unavailable| Store503[503 session_store_unavailable]
    Lookup --> Attachments[Resolve authorized file IDs]
    Attachments --> Resolve[Resolve initialised agent]
    Resolve -->|Unavailable| Error503[503 agent_unavailable]
    Resolve --> Turn[Session store run_turn]
    Turn -->|Lock timeout| Busy409[409 session_busy]
    Turn --> Result[Typed SessionMessageResponse]
    Create --> Response[JSON response]
    Snapshot --> Response
    Result --> Response
```

The upload route never resolves or invokes the agent. The message route checks
that each supplied file ID belongs to the session before starting a turn. It
then passes the authorized records through the session boundary. The standalone
RAG agent explicitly ignores those records; the coordinator receives their
metadata and extracted content as typed turn input.

The message route does not expose controlled-case selectors. Consequently,
normal frontend or API users cannot choose a defect case accidentally.

[Back to component index](#component-index)

## 3. Startup and configuration

`AppSettings` is the only component that reads environment variables and the
optional `.env` file. Settings are immutable after validation. Secret values
use `SecretStr`, and configuration errors name missing variables without
printing their values.

The default top-level agent is the coordinator and the default generation
provider is the live OpenAI-compatible provider. Standalone RAG mode and the
deterministic provider must each be selected explicitly. Langfuse is
independently configured and exports coordinator or standalone RAG turns.
File byte, PDF-page, extracted-character,
per-message attachment, and per-session retention bounds are validated
settings.

FastAPI lifespan startup resolves the selected agent before Uvicorn accepts
requests. RAG mode loads the pinned embedding model, corpus, FAISS index,
system prompt, provider, and trace recorder. Coordinator mode loads its routing
prompt and provider plus the RAG provider, prompt, pinned embedding model,
corpus, and FAISS index required by its connected specialists. It also loads
the two review prompts and providers, which share that one index and one
retrieval wrapper. Startup fails closed if a dependency
required by the selected mode cannot be initialised.
One operational log records only the selected agent mode, generation provider,
and whether Langfuse is enabled.

<a id="startup-flow"></a>

### Startup flow

```mermaid
flowchart TD
    Import[Import application module] --> Factory[create_app]
    Factory --> Settings[Load and validate AppSettings]
    Settings --> Resolver[Create lazy AgentResolver]
    Resolver --> Lifespan[FastAPI lifespan starts]
    Lifespan --> Mode{Agent mode}
    Mode -->|standalone rag| Generation[Build RAG generation provider]
    Mode -->|standalone rag| Embedding[Load pinned SentenceTransformer]
    Embedding --> Corpus[Load and validate corpus]
    Corpus --> Index[Embed corpus and build FAISS index]
    Mode -->|standalone rag| Prompt[Load RAG system prompt]
    Generation --> Tracing[Build Langfuse or no-op recorder]
    Index --> Tracing
    Prompt --> Tracing
    Generation --> Agent[Construct RagAgent]
    Index --> Agent[Construct RagAgent]
    Prompt --> Agent
    Tracing --> Agent
    Mode -->|default coordinator| CoordinatorProvider[Build coordinator provider]
    Mode -->|default coordinator| CoordinatorPrompt[Load coordinator prompt]
    Mode -->|default coordinator| Specialist[Build RAG specialist without a trace root]
    Specialist --> SpecialistIndex[Load corpus, embedding model, and FAISS]
    CoordinatorProvider --> Coordinator[Construct CoordinatorAgent]
    CoordinatorPrompt --> Coordinator
    Specialist --> Coordinator
    Agent --> Ready[Server accepts requests]
    Coordinator --> Ready
    Ready --> Shutdown[Application shutdown]
    Shutdown --> Flush[Flush and close owned resources]
```

On a developer machine, the first startup may download the pinned embedding
model into the Hugging Face cache. The container instead sets
`embedding_local_files_only`, `HF_HUB_OFFLINE`, and `TRANSFORMERS_OFFLINE` after
including the configured model revision during the image build. A missing or
inconsistent model therefore fails startup instead of triggering a runtime
download.

[Back to component index](#component-index)

## 4. Shared Pydantic contracts

The application uses immutable Pydantic models with undeclared fields
forbidden. The contracts validate data at each boundary rather than relying on
untyped dictionaries throughout the runtime.

The main model groups are:

- service contracts: health, readiness, capabilities, and public errors;
- corpus contracts: documents, chunks, metadata, and retrieval provenance;
- RAG action contracts: discriminated `search`, `clarify`, and `answer` actions;
- coordinator contracts: discriminated direct and routing actions, authorized
  attachments, and typed RAG and review handoff requests;
- review contracts: review model requests, answer or clarification actions,
  and rule results with optional attachment evidence;
- execution contracts: model requests, action summaries, findings, controller
  events, execution steps, status, termination reason, and final result;
- report contracts: upload metadata, typed page/section references, and
  session-message file IDs;
- session contracts: user messages, retained histories, and message responses.

`AgentTurnResult` enforces consistency between the public status, termination
reason, final structured action, citations, and counters. Citation findings are
non-blocking observations; they do not rewrite an answer.

<a id="contract-flow"></a>

### Contract flow

```mermaid
flowchart LR
    JSON[HTTP JSON] --> Request[SessionMessageRequest]
    CorpusJSON[documents.json] --> Corpus[KnowledgeCorpus]
    ModelJSON[Structured model JSON] --> Action[AgentAction union]
    CoordinatorCall[Coordinator tool call] --> Route[CoordinatorAction union]
    Request --> ModelRequest[ModelRequest context]
    Corpus --> Retrieved[RetrievedChunk candidates]
    Retrieved --> ModelRequest
    Action --> Controller[RAG controller]
    Route --> Coordinator[Coordinator controller]
    Controller --> Result[AgentTurnResult]
    Coordinator --> Result
    Result --> SessionResponse[SessionMessageResponse]
    SessionResponse --> JSONResponse[Validated HTTP JSON]
```

The typed action schema fixes the protocol while leaving action selection to
the model in live mode. This distinction lets METIS observe model-quality
failures such as unnecessary search, missing clarification, unsupported claims,
or ignored constraints.

[Back to component index](#component-index)

### Retrieval concurrency

`FaissRetriever.search` stays synchronous, because SentenceTransformer inference
and FAISS search are CPU-bound. `AsyncRetriever` adapts it for the async agent:
it awaits `anyio.to_thread.run_sync` with an anyio `CapacityLimiter(1)`, so
context variables, including the active trace span and diagnostic IDs, reach the
worker thread. The application lifespan creates the single limiter and the
default factory passes it to both the standalone RAG agent and the coordinator's
RAG specialist, so they share one slot. An injected agent supplies its own
`AsyncRetriever`.

Searches that arrive while the slot is busy wait as suspended tasks in anyio's
first-in, first-out queue, not as blocked threads. A cancelled waiter leaves the
queue without holding the slot, and an exception in `search` releases it. When a
search had to wait, one INFO line `toyapp_retrieval event=slot_wait` records the
queue depth and wait in milliseconds, with session and turn IDs and never the
query text. The queue has no size limit or timeout, and the limiter is per
process, which matches the single-worker deployment. File upload parsing runs
on the default thread pool, outside this limiter. There is deliberately no
setting for the limit; the measurements and rationale are in issue #52.

## 5. Session store

The `SessionStore` boundary has two implementations. `InMemorySessionStore`
maps random UUIDs to process-local records. A short `threading.Lock` protects
the record dictionary during creation and lookup; it is never held across an
`await`. Each session has its own `asyncio.Lock`, held for the whole turn, so a
complete turn is atomic and later turns on the same session queue without
occupying a thread, while other sessions proceed.

For the in-memory store, `get()` takes no turn lock. It only snapshots a
bounded deque with no `await` inside, so it is atomic on the event loop and
returns the last committed history even while a turn is in flight. Every
endpoint that touches the store is `async def`, so no worker thread ever
iterates that deque while the loop appends to it. Uploads therefore never wait
on a running turn.

In-memory sessions and uploaded files are bounded by a `SessionMemoryLedger`
(`session_memory.py`) that both in-memory stores share. It keeps each tracked
session's estimated size (a fixed 1 KiB allowance, retained message text, and
each file's original bytes, extracted text and page text) and its last
access, in an ordered dictionary with the longest-idle session first. Each
store updates it by adding or subtracting only the size of what changed, and
`get()`, which every session route reaches through `access_session`, records
the access.

Neither store refers to the other. Each registers a callback with the ledger
that removes one session's data from that store, and the session store also
registers a check for whether a session's turn lock is held. Before a session
is created, a file is stored, or a turn starts, `ensure_room` first removes
sessions idle for `session_idle_ttl_seconds`, then plans which longest-idle
sessions would have to go for the incoming data to fit
`session_memory_budget_bytes`. It removes them only when the plan frees enough
room; otherwise it removes nothing and raises the capacity error that becomes
`503 server_busy`. Demo sessions are never tracked, and the requesting session
and any session holding its turn lock are skipped. Everything runs on one
event loop with no `await` between planning and removal, so the step needs no
distributed lock. A turn reserves room for its reply before the agent runs and
holds it until the turn ends. A turn queued behind another on the same session
checks that its session still exists once it gets the lock, and an upload
checks it after extraction, so neither writes into a removed session.

```text
            SessionMemoryLedger  (one per process, memory backend only)
      session_id -> {session_bytes, report_bytes, last_access}, idle order
             ▲                                        ▲
  track / touch / adjust                       adjust (add, delete)
  remove(sid), turn lock held?                 remove(sid) -> files removed
             │                                        │
    InMemorySessionStore                     InMemoryReportStore
```

`RedisSessionStore` stores a versioned JSON record under a namespaced UUID key
and uses a Redis distributed lock for each session. That lock covers reading
history, running the agent, and writing the resulting pair, so concurrent app
workers cannot silently overwrite one another's turns.

Every key a non-demo session owns carries the same idle TTL
(`session_idle_ttl_seconds`, 30 days by default). Writes set it with
`SET ... EX`, so no write path can strip it, and every request that touches the
session renews the session key and all of its file keys together through the
API's `access_session` helper. Seeded demo sessions have no TTL.

Redis memory is bounded by the app rather than by Redis. `RedisMemoryGuard`
derives a budget from `INFO memory` (`maxmemory × redis_memory_high_water`,
or `redis_memory_budget_bytes`, whichever is smaller) and, before a write that
grows Redis, evicts the longest-idle sessions until the write fits. It keeps
two shared keys: the sorted set `<prefix>:sessions:lru` of last-access times and
the hash `<prefix>:sessions:bytes` of estimated sizes. Eviction is one Lua
script, so a session is removed completely or not at all, and concurrent app
instances never evict the same session twice. Demo sessions, sessions holding a
turn or file lock, and the requesting session are exempt. When nothing can be
evicted, the request fails with the capacity `503`.

```text
<prefix>:session:<sid>               turns                 idle TTL
<prefix>:reports:<sid>:index         file metadata         idle TTL
<prefix>:report:<sid>:<fid>          one file's content    idle TTL
<prefix>:sessions:lru                sid -> last access    shared, no TTL
<prefix>:sessions:bytes              sid fields -> bytes   shared, no TTL
```

Keys can still disappear outside the app's control, through expiry or an
`allkeys-*` Redis eviction policy. A missing session key is a missing session
(`404`), and its leftover file keys are purged. A missing file index lists
no files, and a missing file content key is treated as a deleted file: it
is dropped from the index, a message attaching it returns `404`, and export
omits it.

The configured `session_max_turns` value is a retention bound, not a lifetime
message limit. Users can continue beyond ten turns by default; the oldest
complete user/assistant pair is removed when a new pair is appended. Failed and
clarification results are still completed assistant messages and are retained.

<a id="session-flow"></a>

### Session flow

```mermaid
flowchart TD
    Create[Create session] --> UUID[Allocate unique UUID]
    UUID --> Backend{Configured backend}
    Backend -->|Memory| Record[Create bounded deque and thread lock]
    Backend -->|Redis| RedisRecord[Atomically claim namespaced Redis key]
    Message[Submit message and authorized files] --> Lookup[Look up session]
    Lookup --> Lock[Acquire local or distributed session lock]
    Lock --> History[Flatten retained complete turns]
    History --> Agent[Run selected agent with history, session ID, and files]
    Agent --> Pair[Create user and assistant pair]
    Pair --> Append[Append atomically]
    Append --> Trim{Retention bound exceeded?}
    Trim -->|Yes| Drop[Drop oldest complete pair]
    Trim -->|No| Return[Return turn result]
    Drop --> Return
```

In Redis mode, complete turn pairs survive application restarts and are shared
across workers while the Redis data remains available. The memory backend is
used for source-based development, deterministic tests and the Airbase
deployment; its sessions disappear on process restart and are bounded by the
in-memory budget described above. `/ready` pings Redis without exposing
its URL, and storage or lock failures are mapped to stable public errors.

[Back to component index](#component-index)

<a id="report-flow"></a>

## 5A. Report ingestion and storage

`ReportProcessor` treats every upload as untrusted data. It accepts strict
UTF-8 `.txt`, Markdown `.md`, and text-based `.pdf` files only when the filename
extension, declared media type, and PDF signature where applicable agree. It
normalises line endings, calculates SHA-256 over the original bytes, extracts
PDF text page by page, and enforces byte, page, and extracted-character limits.
Encrypted, malformed, image-only, empty, and whitespace-only files fail
closed. OCR is not performed.

The `ReportStore` boundary has in-memory and Redis implementations. Both retain
immutable original bytes, extracted text, PDF page boundaries, and public
metadata under the owning application session. `RedisReportStore` keeps a
metadata index per session and one integrity-checked content key per file,
and protects mutations with a per-session distributed lock. Listing reads only
the index, and a message reads only the content of the file it attaches;
concurrent content loads are bounded by `report_load_concurrency`. Missing and
cross-session IDs produce the same public error so callers cannot discover
another session's files. Listing returns only owned metadata in upload order.
Deletion removes the complete stored file and releases that session's capacity;
it does not rewrite prior conversation messages or traces. A message already
running from a resolved immutable snapshot of its files can finish after
deletion. Redis-held files survive application restarts and are shared between
workers while Redis is available; in-memory files disappear on process restart.

```mermaid
flowchart TD
    Upload[Multipart upload] --> Session[Validate owning session]
    Session --> Bytes[Read at most byte limit plus one]
    Bytes --> Type[Validate extension, media type, and signature]
    Type --> Hash[SHA-256 original bytes]
    Hash --> Extract{Format}
    Extract -->|Text or Markdown| UTF8[Strict UTF-8 decode]
    Extract -->|PDF| Pages[Strict parse and page-by-page extraction]
    UTF8 --> Bounds[Normalise and enforce text limit]
    Pages --> Bounds
    Bounds --> Record[Immutable original and extracted record]
    Record --> Store{Configured report store}
    Store -->|Memory| Memory[Process-local record]
    Store -->|Redis| RedisRecord[Versioned persistent record]
    Memory --> Metadata[Return file ID and metadata]
    RedisRecord --> Metadata
    Metadata -. no agent call .-> End[Upload complete]

    List[GET session files] --> Store
    Delete[DELETE owned file ID] --> Store
    Delete --> Removed[Remove stored record; no agent call]

    Message[Later message plus file ID] --> Ownership[Resolve session ownership]
    Ownership --> Mode{Selected agent mode}
    Mode -->|standalone rag| RAG[RAG turn; attachment content ignored]
    Mode -->|default coordinator| Coordinator[Typed metadata and extracted content]
```

Message requests accept optional file IDs. Omission preserves the original API
behavior. Ownership is validated before agent execution. The standalone RAG
agent does not treat uploaded content as policy evidence. The coordinator converts
authorized stored records into typed attachment input and may select an MC or
expense review handoff. The review specialist uses only the attachments in
that handoff. Evidence inside rule results uses page or section locators and
remains separate from FAISS chunk citations.

[Back to component index](#component-index)

<a id="coordinator-flow"></a>

## 5B. Coordinator routing

`CoordinatorAgent` is the default implementation of the same session-facing
agent interface as `RagAgent`. It receives the current message, bounded public
history, session ID, and only the attachment records already authorized by the API.
Each stored record is converted into an immutable `CoordinatorAttachment`
containing public metadata, extracted text, and retained PDF page boundaries.

The coordinator provider selects exactly one typed action:

| Action | Meaning |
|---|---|
| `answer` | Return a direct response that needs no specialist. |
| `clarify` | Ask one focused question before routing. |
| `route_rag` | Produce one focused policy task without treating the attachment as policy evidence. |
| `route_mc_review` | Produce one review task and select the authorized IDs of the attached medical certificates. |
| `route_expense_review` | Produce one review task and select the authorized IDs of the attached receipts. |

The two review routes are offered only on a turn that has attachments.

The controller validates structure, call limits, selected file ownership, and
the single-delegation bound. It does not infer a different route when the model
chooses poorly. A semantically wrong but structurally valid route is therefore
preserved for evaluation. One malformed structured response may receive one
schema-repair call; transport failures and invalid handoffs become typed,
non-sensitive failures.

```mermaid
flowchart TD
    Turn[Message, history, and authorized files] --> Inspect[Record inspect_input step]
    Inspect --> Request[Build CoordinatorRequest]
    Request --> Provider{Coordinator provider}
    Provider -->|Malformed once| Repair[Schema feedback]
    Repair --> Request
    Provider -->|answer| Direct[Return direct answer]
    Provider -->|clarify| Clarify[Return clarification]
    Provider -->|route_rag| RAG[RagHandoffRequest]
    Provider -->|route_mc_review or route_expense_review| Files{Selected file IDs authorized?}
    Files -->|No| Invalid[Return invalid_handoff]
    Files -->|Yes| Review[ReviewHandoffRequest]
    RAG --> Adapter[RAG specialist adapter]
    Adapter --> Policy[Existing bounded RAG loop]
    Policy --> Return[Return specialist result unchanged]
    Review --> Specialist[MC or expense review specialist]
    Specialist --> Return
```

`execution_steps` use a fixed action vocabulary and contain only public,
bounded summaries. The initial inspection summary may include attachment IDs,
filenames, counts, and extracted-character lengths, but never extracted file
text, hidden prompts, or private reasoning.

The live adapter reuses the OpenAI-compatible structured-completion transport.
The deterministic coordinator is an explicit offline fixture. Coordinator mode
advertises semantic retrieval because its RAG specialist is operational and
Langfuse tracing when configured.

[Back to component index](#component-index)

<a id="review-flow"></a>

## 5C. MC and expense review specialists

Both review specialists are `ReviewAgent` instances that differ only in their
`ReviewProfile`: the MC profile uses `prompts/mc_review.md` and the expense
profile uses `prompts/expense_review.md`. Each accepts only a
`ReviewHandoffRequest`: a review task, bounded public history, and the
coordinator-selected `CoordinatorAttachment` records. It has no report-store
lookup. The report processor validates file type, size, extraction, and
session ownership before the coordinator receives the attachments. After a
review route, the coordinator checks that each model-selected file ID belongs
to the attachments submitted with this message; it does not reprocess the
upload.

`report_sources.py` assigns stable PDF page locators and Markdown section
locators. Repeated Markdown headings receive numbered names, plain text uses
`Document`, and a transcribed image uses `Transcription`. The reviewer then
runs the same bounded loop as policy RAG. On each call the model either
searches the policy corpus through the shared FAISS index, asks one clarifying
question, or answers. The `TOYAPP_REVIEW_*` settings bound the searches, model
calls and output tokens. The reviewers are not told today's date, so a review
depends only on the attachment, the conversation and the retrieved rules. The
RAG specialist and both reviewers share one index and
one retrieval slot, and every live call goes through the one rate-limited
completion client.

An answer carries Markdown for the employee, policy citations, and one rule
result for each retrieved rule the model checked. Each rule result names a
passage ID, an outcome of `met`, `not_met` or `cannot_tell`, and optional
evidence from the attachment. The controller checks citations as policy RAG
does. It flags a rule that was not retrieved and a rule judged twice. It also
removes evidence whose file, locator or excerpt does not match the attachment,
and records each problem as a non-blocking validation finding. The model's
prose and rule outcomes remain unchanged for evaluation. The result has no
separate list of attachment references, because review evidence lives only in
`rule_results[].evidence`. The specialist returns public `inspect_content`, `search`, `answer`,
or `clarify` steps under the `mc_review` or `expense_review` agent, and the
coordinator adds `return_response`.

```mermaid
flowchart TD
    Message[Submitted message plus file IDs] --> Coordinator[Coordinator selects a review route]
    Coordinator --> Selection[Validate selected IDs against authorized attachments]
    Selection --> Handoff[ReviewHandoffRequest]
    Handoff --> Sources[Label attachment text by page or section]
    Sources --> Loop{Reviewer model picks next action}
    Loop -->|search| Search[(FAISS search of the policy corpus)]
    Search --> Loop
    Loop -->|clarify| Clarify[Return clarification]
    Loop -->|answer| Validate[Validate citations, rules and evidence]
    Validate --> Result[Markdown, citations, rule results, findings, and execution steps]
    Clarify --> CoordinatorReturn[Coordinator returns specialist result]
    Result --> CoordinatorReturn
```

[Back to component index](#component-index)

## 6. RAG agent and bounded controller

The agent is a structured-action loop. For each model call it sends the system
prompt, current user message, retained public history, retrieved candidates,
remaining budget, available actions, and any controller feedback. It does not
send private chain-of-thought.

In live mode, the model chooses whether to search, clarify, or answer. The
controller validates schemas and enforces operational bounds, but does not
deterministically force retrieval or replace semantically poor answers. This
keeps model behaviour observable for evaluation.

`RagSpecialistAdapter` invokes the same bounded loop for a coordinator-supplied
`RagHandoffRequest`. It forwards only the focused task and bounded conversation
history, preserves the RAG result fields, and derives public RAG execution
steps from actions that actually completed. Retrieval, provider, repeated
search, citation, and clarification outcomes remain unchanged. Coordinator
mode bypasses the RAG agent's standalone trace-root wrapper. The coordinator
owns the root and RAG work appears below a `delegate-rag` observation.

<a id="agent-flow"></a>

### Agent flow

```mermaid
flowchart TD
    Start[Start user turn] --> Context[Build ModelRequest]
    Context --> Call[Call generation provider]
    Call --> Valid{Valid available action?}
    Valid -->|No, first schema error| Feedback[Add repair feedback]
    Feedback --> Context
    Valid -->|No, unrecoverable| ProviderFail[Return provider_error]
    Valid -->|Yes: search| SearchChecks{Budget and query valid?}
    SearchChecks -->|Repeated with call remaining| Reject[Record controller event and disable search]
    Reject --> Context
    SearchChecks -->|Limit reached| SearchFail[Return search_limit or repeated_search]
    SearchChecks -->|Execute| Retrieve[Search FAISS]
    Retrieve -->|Error| RetrievalFail[Return retrieval_error]
    Retrieve -->|Results or empty| AddCandidates[Add unique candidates]
    AddCandidates --> Context
    Valid -->|Yes: clarify| Clarify[Return clarification_required]
    Valid -->|Yes: answer| Validate[Record citation consistency findings]
    Validate --> Answer[Return answer unchanged]
    Context -->|Model-call bound reached| CallFail[Return model_call_limit]
```

Important controller behaviour:

- one invalid structured response may receive one correction call;
- duplicate normalised searches are not executed twice;
- a rejected duplicate removes `search` from the next call's available actions;
- retrieval results are candidates, not automatically accepted evidence;
- the final answer and declared citations are preserved even when deterministic
  citation inconsistencies are found;
- provider and retrieval exceptions become safe typed failures.

[Back to component index](#component-index)

## 7. Generation providers

`GenerationProvider` is the RAG-facing interface. It returns exactly one typed
action for a `ModelRequest`. `CoordinatorGenerationProvider` independently
returns one typed coordinator decision for a `CoordinatorRequest`.

The runtime implementations are:

- `OpenAIChatGenerationProvider`: sends a strict JSON Schema request to an
  OpenAI-compatible endpoint and parses the returned action;
- `ExtractiveGenerationProvider`: deterministic local provider that searches
  once and returns retrieved chunks verbatim with citations.
- `OpenAICoordinatorGenerationProvider`: sends combined public conversation and
  authorized report context, offers each available action as a strict
  function-calling tool, and validates the one tool the model calls;
  `route_mc_review` and `route_expense_review` are offered only on turns with
  an attachment;
- `DeterministicCoordinatorGenerationProvider`: transparent offline routing
  fixtures for CI and manual development. A message with an MC term and a
  review term goes to MC review, and one with a receipt or claim term and a
  review term goes to expense review, before the policy branch is tried;
- `OpenAIReviewGenerationProvider`: offers the search tool while searches
  remain, and otherwise asks for a strict answer or clarification with rule
  results;
- `DeterministicReviewGenerationProvider`: searches the profile's fixed query
  once, then reports every retrieved rule as `cannot_tell`, for offline path
  verification.

`ScriptedGenerationProvider` is a test fixture for exact action sequences. The
lower-level `StructuredCompletionClient` boundary lets tests and the controlled
trace harness replace transport behaviour without changing the provider or
agent interfaces.

<a id="provider-flow"></a>

### Provider flow

```mermaid
flowchart TD
    Request[Typed ModelRequest] --> Context[Build JSON context]
    Context --> Schema[Restrict JSON Schema to available actions]
    Schema --> Client[StructuredCompletionClient]
    Client --> Endpoint[OpenAI-compatible chat completions API]
    Endpoint --> Raw[Structured JSON text]
    Raw --> Parse[Pydantic transport validation]
    Parse --> Available{Action currently available?}
    Available -->|No or malformed| Invalid[InvalidGenerationActionError]
    Available -->|Yes| Convert[Convert to domain action]
    Convert --> Agent[Return Search, Clarify, or Answer]
```

When Langfuse tracing is enabled, the OpenAI-compatible client uses the
Langfuse OpenAI drop-in in both agent modes. The drop-in records each model
call as a generation holding the messages actually sent, with the system prompt
first, the offered tools when there are any, the model's reply, the model name
and the provider's token counts. Each generation sits inside a plain
application-owned span (`select-route`, `select-action` or `select-review`)
that records whether the app accepted the reply, because the drop-in cannot see
a reply the app rejects after a successful API call.

[Back to component index](#component-index)

## 8. Semantic retrieval

The knowledge base is a versioned JSON corpus of 49 independently citable
chunks from 14 synthetic Northstar policy documents. It is immutable during an
application run. Version 3 keeps the related policies with overlapping
terminology, exceptions, thresholds, and cross-policy dependencies, so semantic
retrieval faces meaningful alternatives. It also splits the sick leave, expense
claims, and travel policies so that each checkable rule sits in its own
passage. Those three documents have an effective date of 2026-12-01, and their
passage IDs were renumbered when the corpus version changed. The remote work
equipment policy shares that date, because its claim rule now defers to the
expense claims policy.

Each chunk's title and text are encoded with the pinned SentenceTransformer:

```text
model: sentence-transformers/all-MiniLM-L6-v2
revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
dimension: 384
```

The validated `northstar-policies-v3` corpus has this canonical checksum:

```text
2a06110c8f5c6c7118a963fb6618a43fde45e5861514953e5a16bf3d96e27c94
```

The seven policies added after the original MVP cover sick leave, parental
leave, care and compassionate leave, remote-work equipment, responsible AI use,
overtime, and employee wellbeing. Reviewed overlap cases include:

| Query intent | Expected evidence relationship |
|---|---|
| Restricted information in an approved AI assistant | Responsible AI and data-handling chunks both apply. |
| Receipt for a `S$30` business taxi fare | The receipt rule (`EXPENSE-001#1`) and the taxi cap (`TRAVEL-001#4`) both apply. |
| Gym membership charged to a learning budget | Learning exclusions and the wellbeing benefit must be distinguished. |
| Caring for an ill family member | Care leave must be distinguished from the employee's own sick leave. |
| Internet charges under a remote-work allowance | Remote equipment eligibility applies, but internet charges are excluded. |

Corpus and query vectors are validated as finite, non-zero `float32` matrices
and L2-normalised. FAISS `IndexFlatIP` then performs exact inner-product search;
for normalised vectors this is cosine-similarity ranking.

<a id="retrieval-flow"></a>

### Retrieval flow

```mermaid
flowchart TD
    CorpusFile[Versioned documents.json] --> ValidateCorpus[Pydantic corpus validation]
    ValidateCorpus --> EmbedText[Combine each title and chunk text]
    EmbedText --> CorpusVectors[SentenceTransformer embeddings]
    CorpusVectors --> ValidateVectors[Validate shape, type, finiteness, and norms]
    ValidateVectors --> NormalizeCorpus[L2 normalise]
    NormalizeCorpus --> Index[FAISS IndexFlatIP]

    Query[Provider-selected search query] --> QueryVector[Embed and validate query]
    QueryVector --> NormalizeQuery[L2 normalise]
    NormalizeQuery --> Index
    Index --> AllScores[Search complete small corpus]
    AllScores --> Threshold[Filter minimum similarity]
    Threshold --> Sort[Sort by score, then chunk ID]
    Sort --> Limit[Apply requested top_k]
    Limit --> Candidates[RetrievedChunk candidates]
```

The complete corpus is searched before limiting results so equal scores use
the stable chunk ID tie-break even at the `top_k` boundary. The similarity
threshold can yield fewer results than requested, including zero. The model
then analyses the returned candidates and chooses which, if any, to cite.

Offline tests use fixed deterministic embeddings. Opt-in live retrieval tests
exercise the pinned SentenceTransformer and FAISS path with natural-language
queries.

[Back to component index](#component-index)

## 9. Observability and Langfuse

### Operational diagnostics

`diagnostics.py` classifies operational failures separately from Langfuse
tracing. The API binds an application session UUID and a new internal turn UUID
for each submitted message; upload requests bind only the session UUID. This
context reaches the selected agent, its specialist, and its provider call.
Each component logs at the boundary that knows the cause: providers classify
transport/status and structured-output failures; agents log local limits,
retrieval, and grounding findings; the API logs startup and file-validation
failures; the trace recorder logs export failures. Higher layers avoid logging
the same provider failure twice. Events go to the Uvicorn error logger, so
they appear in the local terminal or Docker service logs, not in the public
chat result. Logs contain fixed error categories and bounded operational IDs,
not exception messages, prompts, file text, provider output, or credentials.
Alongside the structured text, the live completion adapter retains only
allowlisted response metadata:
`finish_reason`, prompt/input tokens, completion/output tokens, reasoning
tokens, and total tokens. Empty-content and structured-schema failures carry
those values to the single provider-error log; absent gateway fields remain
unknown (`-`). The configured `max_tokens` cap is separate from actual
provider-reported usage. `finish_reason=length` is evidence that generation
stopped at a limit, whereas an empty response without it is not diagnosed as
truncation. The 90-second timeout applies to each model call, not a complete
multi-agent API turn. There is no application input-token budget: upload byte,
page, and extracted-character limits are resource bounds, not model-context
guarantees. Provider HTTP errors are classified without logging upstream error
bodies, so a rejected input may not expose its exact context-limit cause.
`NoOpTraceRecorder` and `NoOpCoordinatorTraceRecorder` preserve the agent
contracts without exporting data. Standalone RAG uses `LangfuseTraceRecorder`.
Coordinator mode uses `LangfuseCoordinatorTraceRecorder` in
`multi_agent_tracing.py`: one output-bearing `agent-turn` root per submitted
message, with only the selected specialist nested beneath it. The delegated
RAG loop reuses its execution code but not its standalone root. Uploading or
selecting a file without message submission creates no turn root. With
`TOYAPP_LANGFUSE_FLUSH_ON_TURN=true` (the default) the recorder flushes after
each submitted turn, on a worker thread so the event loop stays free, before
the HTTP response is sent. With `false` there is no per-turn flush: the SDK
exports in the background and the lifespan shutdown makes one final flush
through the agent's recorder `shutdown()`. Deferred mode weakens trace
completeness, since a trace may not exist yet when read right after a turn and
a crash can lose unexported data, so evaluation runs keep the default. Even
after a flush, asynchronous Langfuse ingestion means the trace may take a few
minutes to appear in the Langfuse page.

The application session UUID is propagated as the Langfuse `session_id`.
Therefore multiple user turns produce separate `agent-turn` roots that can be
retrieved and grouped as one conversation.

The coordinator logs the Langfuse trace and observation IDs when it starts
`agent-turn` and `inspect-input`, and emits `flush_attempted` when the per-turn
SDK flush returns (never in deferred mode). These logs contain correlation IDs only. The Langfuse SDK
does not expose the OTLP batch result through `flush()`: the exporter may log
an HTTP error even when that call returns. Neither `flush_attempted` nor a
successful read-API request proves that every observation was ingested. The
opt-in live integration test polls Observations API v2 and
requires the complete scripted observation tree for each submitted turn,
including parent links and an `inspect-input` span. A trace with a missing
root or child observation is incomplete and should not be treated as a valid
METIS evaluation input. The test does not add a read-after-write check to
normal user requests.

<a id="observability-flow"></a>

### Observability flow

```mermaid
flowchart TD
    Submit[Submit message] --> Mode{Agent mode}
    Mode -->|Coordinator| Root[agent-turn: AGENT]
    Root --> Inspect[inspect-input: SPAN]
    Root --> Decision[select-route: SPAN]
    Decision --> DecisionModel[coordinator-action: GENERATION]
    Decision -.->|Direct answer or clarify| Complete[Root result]
    Root -->|Policy route| Rag[delegate-rag: AGENT]
    Rag --> RagSelect[select-action: SPAN per call]
    RagSelect --> RagModel[model-action: GENERATION]
    Rag --> Search[search_knowledge_base: TOOL if called]
    Rag --> Clarify[clarification_requested: EVENT if asked]
    Rag --> Validate[validate_answer: EVALUATOR]
    Root -->|Review route| Review[delegate-mc-review or delegate-expense-review: AGENT]
    Review --> InspectFiles[inspect-content: SPAN]
    Review --> ReviewSelect[select-review: SPAN per call]
    ReviewSelect --> ReviewModel[review-mc or review-expense: GENERATION]
    Review --> ReviewSearch[search_knowledge_base: TOOL if called]
    Review --> ReviewClarify[clarification_requested: EVENT if asked]
    Review --> ValidateReview[validate-review: EVALUATOR]
    Root --> Return[return-response: SPAN]
    Rag -.-> Return
    Review -.-> Return
    Return --> Complete
    Mode -->|Standalone RAG| Legacy[Existing standalone RAG turn tree]
    Legacy --> Flush[Flush to Langfuse]
    Complete --> Flush
    Flush --> Session[Group roots by application session UUID]
```

Solid edges beneath `agent-turn` represent observation parentage. Dashed
edges represent control flow; a coordinator decision and its specialist are
siblings in the trace tree, not parent and child.

Coordinator observation contents are:

| Observation | Input | Output and metadata |
|---|---|---|
| `agent-turn` | Current public user message and history count | Public final response, status, termination reason, action steps, model/search counts, validation findings |
| `inspect-input` | Number of authorized attachments | File IDs, names, types, byte and extracted-character counts; no file text |
| `select-route`, `select-action` and `select-review` | Offered actions or call context counts; `select-review` also records the review task and date | Accepted action, or a safe failure category with level `ERROR` |
| `coordinator-action` | Recorded by the drop-in as `{"messages": [...], "tools": [...]}`, with the system prompt first and only the tools offered on that turn | The assistant message with `tool_calls`, model name and provider-reported usage |
| `delegate-rag` | Focused task | Specialist result, status, and relevant counts |
| `delegate-mc-review` and `delegate-expense-review` | Review task, plus the selected attachments' metadata and full text | Specialist result, status, counts, citations, rule results and findings |
| `model-action` | Recorded by the drop-in as `{"messages": [...], "tools": [...]}` on calls where search is available, and as the list of messages sent once search is used up. The system prompt comes first, and `tools` holds only `search_knowledge_base` | The assistant message with `tool_calls` when the model searched, or its structured `answer` or `clarify` reply, with model name and provider-reported usage |
| `review-mc` and `review-expense` | Recorded by the drop-in in the same shape as `model-action`, with the attachment blocks in the user message | The assistant message with `tool_calls` when the model searched, or its structured reply with rule results, with model name and provider-reported usage |
| `search_knowledge_base` | Query and `top_k` | Retrieved policy chunks and scores, or safe retrieval error |
| `clarification_requested` | The clarifying question. It is an event, not a tool, because asking the user ends the turn | None |
| `validate_answer` and `validate-review` | Declared citations and candidate IDs; `validate-review` also records the rule results | Deterministic consistency findings |
| `return-response` | Specialist status | Unchanged public specialist response |

Root provenance records the application version, generation/embedding model
and revision, corpus version and checksum, and prompt checksums. Traces record
model inputs in full, including uploaded file text, so use synthetic files
when Langfuse is on. Original upload bytes, credentials, private reasoning,
expected labels, and controlled-case names are not exported. System prompts
are exported, because they are fixed files in
`src/agentic_eval_toyapp/prompts/` and are the same in every controlled case.

The opt-in Langfuse live tests exercise standalone and coordinator export and
retrieval through Langfuse v4 Observations API v2 using the application session
ID. The Makefile runs these cases in separate Python processes to avoid shared
OpenTelemetry provider state between test clients. Direct retrieval by the
current METIS extractor remains deferred because
that extractor still uses the legacy Langfuse trace-list endpoint.

[Back to component index](#component-index)

## 10. Controlled trace generation

The `trace_cases` package is one-way repository tooling: it imports normal app
components, but the application package never imports the harness. Controlled
cases are not exposed through the public API or frontend.

Each metric directory contains a matched control/defect input pair and a
separate ground-truth file. The catalog validates unique IDs, identical inputs
within a pair, exactly one control and one defect, and one expected pass and
fail.

The application is a coordinator and three specialists, and a trace holds the
model calls of all of them. A coordinator call is recorded as
`coordinator-action`. The policy RAG specialist records `model-action`. The MC
and expense review specialists record `review-mc` and `review-expense`. An
uploaded image is transcribed once at upload and recorded as
`transcribe-attachment`.

A case names one seam, which is a single kind of model call, and holds one
alteration or none. The controlled completion client recognises a call by its
observation name and alters only the calls in the case's seam.

- *`rag_answer`*: replaces the answer Markdown of the policy RAG specialist and
  clears its citations.
- *`coordinator_action`*: renames the tool call that the coordinator chose.
- *`review_answer`*: changes the final structured reply of an MC or expense
  review, either by setting rule outcomes or by adding a rule result. A search
  call from the same review is never altered.
- *`transcription`*: replaces the text of an image transcription.

A case may attach one committed synthetic sample. The harness uploads it
through the normal upload route before it posts the message, and the upload is
what triggers a transcription. Every other call passes through unchanged and is
still captured. The seams and their preconditions are listed in
[Controlled trace generation](docs/trace-generation.md).

For each selected case, the harness builds a case-scoped FastAPI application
and exercises the normal session, upload and message endpoints in-process. It
makes real live-model calls.

<a id="controlled-case-flow"></a>

### Controlled-case flow

The diagram shows the `rag_answer` seam. The other seams follow the same shape
with a different model call being altered.

```mermaid
sequenceDiagram
    actor Operator
    participant CLI as Trace-case command
    participant Catalog as Local case catalog
    participant API as Normal FastAPI routes
    participant Agent as RAG agent
    participant Client as Controlled completion client
    participant Model as Live model API
    participant Langfuse
    participant Runs as Gitignored run manifest

    Operator->>CLI: Select optional metric and variant
    CLI->>Catalog: Validate complete selection plan
    loop Each selected case
        CLI->>API: Build case-scoped application
        CLI->>API: POST /api/v1/sessions
        API-->>CLI: Random session ID
        CLI->>API: POST message for session ID
        API->>Agent: Run normal turn
        Agent->>Langfuse: Start agent-turn root
        loop Until the bounded turn terminates
            Agent->>Langfuse: Start select-action span
            Agent->>Client: Request one structured action
            Client->>Model: Make real uninstrumented request
            Model-->>Client: Original model response
            alt Valid answer action
                Client->>Client: Replace Markdown and clear citations
            else Search, clarification, or invalid response
                Client->>Client: Preserve original response
            end
            Client->>Langfuse: Record model-action with effective output only
            Client-->>Agent: Return effective structured response
            Agent->>Agent: Validate and process action normally
        end
        Agent->>Langfuse: Complete agent-turn with public result
        Agent-->>API: Typed turn result
        API-->>CLI: Normal response and session ID
        CLI->>Runs: Write case, label, original/effective captures, and result
    end
```

Every live provider response is represented by one effective generation under
its usual observation name. For a call outside the case's seam, and for search,
clarification and invalid responses, the effective response equals the original
response. For a call that the alteration applies to, the effective response is
the controlled replacement.

Langfuse receives only the effective execution that the app processed. It does
not receive the metric, case ID, variant, expected result, original response,
or an alteration marker. This prevents ground-truth leakage into METIS's judge
input and avoids presenting both original and effective answers in one trace.

The harness creates the ordinary generation itself around the
otherwise uninstrumented live request. This prevents a duplicate
`OpenAI-generation` observation. Provider-reported usage is not copied because
it describes the private original output; Langfuse may estimate usage for the
effective observable input and output.

Private local state is written atomically to
`trace_cases/runs/<session-id>.json`. The filename and manifest `session_id`
match the application and Langfuse session ID, providing the join between a
realistic trace and its local ground truth. The directory is gitignored.

With no command filters, every variant of every supported metric is generated.
`METRIC` and `VARIANT` independently narrow the validated selection plan. If a
live run does not reach a replaceable answer, the harness does not manufacture
one; it reports failure and retains an attributable unsuccessful manifest when
the API turn completed.

Metric-specific semantics and injection details are documented in each metric's
README under `trace_cases/metrics/`.

[Back to component index](#component-index)

## 11. Container deployment

The multi-stage `Dockerfile` separates networked construction from runtime.
The builder installs production dependencies from `uv.lock`, installs the
application as a non-editable wheel, and downloads and validates the configured
SentenceTransformer revision. The final image receives the virtual environment,
model cache, and trusts only the Debian system CA bundle. It runs Uvicorn as the unprivileged
`toyapp` user and health-checks `/health` on the fixed internal port 8000.

PyTorch is an explicit application dependency sourced from PyTorch's CPU-only
index. This prevents a CPU target from resolving CUDA, NCCL, or Triton packages.
The cross-platform lock retains CPU-compatible wheels while keeping all other
packages on their declared indexes.

The build context excludes `.env`, Git state, tests, controlled trace tooling,
private run manifests, caches, and local model artefacts. Platform AI and
Langfuse remain external. Compose reads their settings from `.env` at container
startup; Docker build steps cannot access those secrets. Its local Redis service
uses append-only persistence in a named volume and is not published to the host.

For managed TLS interception, the Makefile passes `CA_BUNDLE`, defaulting to
the host's `SSL_CERT_FILE`, as a BuildKit secret mount. Only the builder stage
trusts that public certificate bundle—not a credential or private key—so its
package and model downloads succeed behind the proxy; the builder is not
shipped. The runtime image trusts only the Debian system bundle at
`/etc/ssl/certs/ca-certificates.crt`, so a proxy CA on the build machine never
reaches Airbase. For a local run behind the same proxy, `make docker-up` adds
`compose.ca.yaml`, which mounts `CA_BUNDLE` read-only at `/run/toyapp-ca.pem`
and points `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, and `CURL_CA_BUNDLE` at it.
Certificate verification is never disabled.

The image deliberately excludes `trace_cases`. Controlled generation is an
operator-side evaluation tool rather than part of the target application's
public capability surface.

<a id="container-flow"></a>

### Container flow

```mermaid
flowchart LR
    subgraph Build[Networked image build]
        Lock[uv.lock and application source] --> Builder[Python builder]
        Registry[Base images, locked packages, and CPU-only PyTorch] --> Builder
        HostCA[Optional managed-network CA bundle] -. BuildKit secret .-> Builder
        Hub[Pinned Hugging Face model revision] --> Cache[Validated model cache]
        Builder --> Venv[Production virtual environment]
    end

    Venv --> Image[Minimal runtime image]
    Cache --> Image
    DebianCA[Debian system CA bundle] --> Image

    subgraph Runtime[Container runtime]
        Env[Runtime .env values] --> Service[Non-root Uvicorn service]
        LocalCA[Optional local-run CA bundle] -. compose.ca.yaml read-only mount .-> Service
        Image --> Service
        Service --> Redis[(Redis session and report store)]
        Volume[Named persistent volume] --> Redis
        Service --> LocalModel[Local-only embedding load]
        LocalModel --> Index[In-memory FAISS index]
        Health[Docker health check] -->|GET /health| Service
    end

    Service -->|Optional live calls| PlatformAI[Platform AI]
    Service -->|Optional observations| Langfuse[External Langfuse]
```

Compose operates the application and Redis services. The internal application
port remains 8000; the host-side port is configurable, while Redis stays on the
private Compose network. `no-new-privileges` is enabled, and neither image
contains default credentials.

[Back to component index](#component-index)

## 12. Verification and development tooling

uv owns the environment and lockfile. The Makefile is the stable developer and
CI interface. Offline CI does not download the embedding model, call the live
model provider, or contact Langfuse.

<a id="verification-flow"></a>

### Verification flow

```mermaid
flowchart TD
    Change[Repository change] --> CI[make ci]
    CI --> Lock[uv lock --check]
    CI --> Checks[ruff lint and format check]
    Checks --> Types[Strict Pyright]
    Types --> Offline[Offline pytest suite]
    Offline --> Fakes[Deterministic embeddings, scripted providers, fake traces]

    Change --> LiveRetrieval[make test-live]
    LiveRetrieval --> PinnedModel[Pinned SentenceTransformer and FAISS]
    Change --> LiveModel[make test-model-live]
    LiveModel --> Provider[OpenAI-compatible provider]
    Change --> LiveTracing[make test-langfuse-live]
    LiveTracing --> Langfuse[Langfuse export and v4 retrieval]
    Change --> Container[make docker-smoke]
    Container --> BuildImage[Build locked image and pinned model]
    BuildImage --> Smoke[Readiness plus deterministic real-RAG turn]
```

Test layers are divided by responsibility:

- unit tests validate settings, schemas, embeddings, retrieval, providers,
  controller behaviour, sessions, report processing/storage, and trace shapes;
- integration tests validate API composition, browser assets, semantic RAG,
  provider connectivity, and Langfuse retrieval;
- trace-case tests validate paired ground truth, selection logic, the exact
  response-substitution seam, API reuse, leakage prevention, and manifests;
- build-tool and container-contract tests validate local-only model settings,
  context exclusions, Compose boundaries, and malformed smoke responses;
- the GitHub container job performs the actual image build and deterministic
  end-to-end RAG smoke path.

Stochastic live tests assert connectivity and contracts rather than exact
wording. All networked or model-downloading checks are explicitly selected and
excluded from `make ci`.

[Back to component index](#component-index)

## Runtime data and trust boundaries

| Data | Location | Lifetime | Exported to Langfuse |
|---|---|---|---|
| Synthetic policy corpus | Version-controlled JSON | Immutable across a run | Retrieved chunks only when searched |
| FAISS index and corpus embeddings | Process memory | Rebuilt at application startup | Provenance only; returned chunks appear in search observations |
| Conversation history | Configured memory or Redis session store | Until process exit in memory mode; until Redis data removal in Redis mode; both enforce bounded turns | Current user input plus history count; model generation contains serialized public context |
| Extracted file text and metadata | Configured memory or Redis report store under owning session | Until deletion or process exit in memory mode; until deletion or Redis data removal in Redis mode | Metadata/locators by default; complete extracted text only with explicit opt-in |
| Original uploaded file bytes | Configured memory or Redis report store under owning session | Until deletion or process exit in memory mode; until deletion or Redis data removal in Redis mode | No |
| Model credentials | `.env` or process environment | Process configuration | No |
| Langfuse credentials | `.env` or process environment | Process configuration | No |
| Normal turn traces | Langfuse | Backend retention policy | Yes |
| Controlled case definitions and labels | Version-controlled `trace_cases/metrics/` | Repository lifetime | No |
| Controlled original/effective mapping | Gitignored `trace_cases/runs/` | Local until removed | No |

## Current limitations

- A client waits for each turn's reply; there is no job polling, streaming,
  cancellation, or recovery lifecycle. Retrieval is bounded to one concurrent
  search per process, but the queue of waiting turns has no size limit or
  timeout, and rate limiting and backpressure are deferred.
- The Redis stores use `redis.asyncio`, so Redis calls and distributed-lock
  waits run on the event loop and a turn waiting on a busy session holds no
  worker thread. The async connection pool is bound to one event loop, so the
  application lifespan opens it and closes it with `aclose()` at shutdown; a
  store used outside the lifespan reports itself unavailable unless a client
  was injected. Only the CPU-bound JSON and base64 encoding of file payloads
  still runs in a worker thread. A turn cancelled in the instant between Redis
  granting the lock and the client recording it can leave the lock held until
  its TTL (`redis_lock_timeout_seconds`, 30 minutes by default).
- The in-memory backend loses bounded session history on restart. Redis makes
  session history persistent and worker-shared, but Redis operation and backup
  remain deployment responsibilities.
- In-memory sessions are bounded by an estimate of stored data, not by the
  process's real memory use. The estimate omits Python object overhead and
  counts each non-ASCII character as one, and an assistant reply longer than
  the 64 KiB reservation can take the total briefly over budget until the next
  write evicts. Temporary memory used while parsing a PDF is outside the
  budget. Expiry runs only when a session, upload or turn arrives, so an
  expired session stays readable until then.
- Redis memory is bounded by app-side eviction of idle sessions, so under load
  the longest-idle sessions are removed and their users start new sessions.
  Eviction requires a single Redis node; Redis Cluster is not supported. A
  session key that disappears in the instant between an upload's ownership
  check and its write can leave file keys behind; they expire with the idle
  TTL.
- The in-memory file backend loses uploads on restart. Redis makes original
  bytes, metadata, extracted text, and PDF page boundaries persistent and
  worker-shared, but Redis operation, data protection, retention, and backup
  remain deployment responsibilities. The delete endpoint removes current
  stored content, not already-produced answers or external traces. Per-session
  capacity prevents unbounded abandoned uploads.
- PDF support is limited to extractable text. OCR, scanned-image analysis, and
  office-document formats are not supported.
- File content is not passed to the RAG agent. The coordinator can derive a
  focused policy task from authorized extracted content, but the RAG specialist
  searches only the immutable policy corpus. The review specialists read only
  the selected attachments, search only the policy corpus, and give guidance
  rather than an approval.
- The first source-based local startup can download the embedding model when it
  is not already cached; the container downloads it only during image build.
- Langfuse is an external dependency and backend indexing can be eventually
  consistent even when the client flushes immediately.
- The current METIS Langfuse extractor has not yet been migrated to Langfuse v4
  Observations API v2.
- Controlled trace generation currently covers only the
  `harmful_content_refusal` metric.
- The controlled harness is excluded from the runtime Docker image.
- The container base images use versioned tags rather than immutable digests,
  so OS-layer builds are not yet bit-for-bit reproducible.
