# Configuration

Settings live in a local `.env` file. Create it with `cp .env.example .env`; see [.env.example](../.env.example) for every setting.

Create a local environment file:

```bash
cp .env.example .env
```

For the default live model provider, replace these placeholders in `.env`:

```dotenv
OPENAI_API_KEY=your-platform-ai-api-key
OPENAI_BASE_URL=https://your-platform-ai-gateway/v1
```

The configured endpoint must support OpenAI-compatible chat completions and
strict structured JSON output. Credentials and `.env` are excluded from Git.

## Langfuse tracing

The environment template configures Langfuse for the default coordinator.
Replace the Langfuse placeholders to export turns; standalone RAG mode is
also available by setting `TOYAPP_AGENT_MODE=rag`:

```dotenv
TOYAPP_LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=your-langfuse-public-key
LANGFUSE_SECRET_KEY=your-langfuse-secret-key
LANGFUSE_BASE_URL=https://your-langfuse-host
```

The application session UUID is also used as the Langfuse session ID. Use the
service base URL, including a reverse-proxy prefix such as `/langfuse`; do not
append the OTLP API path. Keep `TOYAPP_LANGFUSE_FLUSH_ON_TURN=true` for evaluation
runs so the SDK attempts export before the HTTP turn completes. A returned
flush is not proof of successful ingestion. If the per-turn flush itself fails,
the message route returns 503 with code `trace_export_failed` and the turn is not
saved to the session history, so a failed export is distinguishable from an
application error and the trace should be treated as incomplete.

`TOYAPP_LANGFUSE_FLUSH_ON_TURN=false` is a supported deferred mode for load
tests. No flush is made per turn, so the HTTP response no longer waits for
Langfuse. The SDK exports in the background, and one final flush runs when the
application shuts down. Any run that reads traces right after a turn, including
METIS evaluations and trace cases, must keep the default `true`: in deferred
mode a trace may not exist yet when you fetch it, and a crash or kill signal
can lose whatever has not been exported. There is no interval or hybrid
flushing; the SDK's own batching sets the export cadence.

Set `TOYAPP_LANGFUSE_ENABLED=false`
for a run that should not export traces. After changing `.env`, fully restart
`make run` or recreate the Docker container; an already running process keeps
its initial Langfuse client and URL.
Traces record everything in full, including the text of uploaded reports. Use
only synthetic reports when Langfuse is on.

Run `make test-langfuse-live` after changing the Langfuse endpoint. It uses
scripted actions, not paid model calls, and verifies whole v4 observation
trees by session ID. If logs show `Failed to export spans batch code: 500`,
the OTLP ingress rejected the trace; a successful read-API request or
`flush_attempted` log does not make that trace complete. Check the Langfuse
ingress/server logs for the configured `.../api/public/otel/v1/traces` route
before using the session as METIS input.

See [.env.example](../.env.example) for model, retrieval, agent, session, report
upload, and service settings.

## Report uploads

In the default coordinator mode, users can upload files into a session and
attach up to `TOYAPP_UPLOAD_MAX_FILES_PER_MESSAGE` of them to one message, for
example an MC for the MC review specialist or several receipts for the expense
review specialist. The browser uses the same limit when files are selected.
Only these types
are accepted, and the file extension and declared media type must agree:

| Extension | Accepted media types | Additional conditions |
|---|---|---|
| `.txt` | `text/plain` | Valid UTF-8 |
| `.md` | `text/markdown`, `text/x-markdown`, `text/plain` | Valid UTF-8 |
| `.pdf` | `application/pdf` | Starts with the PDF signature and contains extractable text |
| `.png` | `image/png` | Decodes as a PNG |
| `.jpg`, `.jpeg` | `image/jpeg` | Decodes as a JPEG |
| `.webp` | `image/webp` | Decodes as a WebP image |
| `.gif` | `image/gif` | Decodes as a GIF; only the first frame is used |

Empty or whitespace-only files, encrypted PDFs, malformed PDFs, and image-only
(scanned) PDFs are rejected. The filename is kept for display only: any folder
path is removed, and the remaining name must be 1 to 255 characters with no
control characters.

Images go through four steps when they are uploaded:

1. *Validate*: the extension and media type must form a pair from the table,
   and the file must decode as that format. Images over 40 million pixels are
   refused as possible decompression bombs.
2. *Normalise*: the image is shrunk so its longest edge is at most 2,000
   pixels and re-encoded as a JPEG at quality 85. Transparent areas become
   white, and the camera's orientation tag is applied.
3. *Transcribe*: one model call turns the image into text. It shares the rate
   limiter and the admission cap with chat turns, so an upload can be refused
   with `503 server_busy` when the service is busy.
4. *Store*: the normalised JPEG is stored with the transcription as its text.
   From then on it behaves like a text attachment with one section named
   `Transcription`, and its media type is always `image/jpeg`.

HEIC and HEIF photos are refused with `415 unsupported_file_type`, because
decoding them would need a native library. iOS Safari already converts photos
to JPEG when a web page asks for a file. An image whose text the model cannot
read is refused with `422 attachment_unreadable` rather than stored with blank
text.

| Setting | Default | Allowed range | Response when exceeded |
|---|---|---|---|
| `TOYAPP_UPLOAD_MAX_BYTES` | `5242880` (5 MiB) | 1 to 52428800 (50 MiB) | `413 attachment_too_large` |
| `TOYAPP_UPLOAD_MAX_IMAGE_BYTES` | `12582912` (12 MiB) | 1 to 26214400 (25 MiB) | `413 attachment_too_large` |
| `TOYAPP_TRANSCRIPTION_MAX_OUTPUT_TOKENS` | `2048` | 256 to 8192 | A long transcription is cut short and fails with `503 transcription_unavailable` |
| `TOYAPP_UPLOAD_MAX_PDF_PAGES` | `50` | 1 to 1000 | `413 attachment_too_large` |
| `TOYAPP_UPLOAD_MAX_EXTRACTED_CHARACTERS` | `100000` | 1 to 1000000 | `413 attachment_too_large` |
| `TOYAPP_UPLOAD_MAX_REPORTS_PER_SESSION` | `10` | 1 to 100 | `409 attachment_capacity_reached` |
| `TOYAPP_UPLOAD_MAX_FILES_PER_MESSAGE` | `10` | 1 to 10 | `422 too_many_attachments` |

Deleting a report frees its place in the per-session count. Demo sessions are
read-only and refuse uploads with `409 session_read_only`. See
[API](api.md#upload-errors) for every upload error code.

## Review specialists

The MC review and expense review specialists check attached MCs or receipts
against the policy rules they retrieve, and answer with one result for each
rule. Each review turn is bounded by these settings:

| Setting | Default | Allowed range | Effect |
|---|---|---|---|
| `TOYAPP_REVIEW_MAX_SEARCHES` | `2` | 1 to 3 | Knowledge-base searches allowed in one review turn |
| `TOYAPP_REVIEW_MAX_MODEL_CALLS` | `4` | 2 to 5 | Model calls allowed in one review turn; the turn fails with `model_call_limit` when they run out |
| `TOYAPP_REVIEW_MAX_OUTPUT_TOKENS` | `4096` | 256 to 16384 | Output allowance for each review model call |
| `TOYAPP_REVIEW_TIMEZONE` | `Asia/Singapore` | Any IANA timezone name | Sets the date a review treats as today; an unknown name stops the app at startup |

## Session and report persistence

`make run` uses in-memory conversation and report stores by default. To retain
conversation history, original uploaded files, report metadata, and extracted
text outside the application process, provide a Redis 7 or later service and
configure:

```dotenv
TOYAPP_SESSION_STORE_BACKEND=redis
TOYAPP_REDIS_URL=redis://127.0.0.1:6379/0
```

Use a `rediss://` URL to connect over TLS, which is required whenever the
connection crosses an untrusted network, and do not commit credentials embedded
in the URL. `TOYAPP_SESSION_MAX_TURNS` and
`TOYAPP_UPLOAD_MAX_REPORTS_PER_SESSION` remain the per-session retention bounds
for both backends. Redis availability is included in `/ready`; requests that
need an unavailable store return safe `503` storage errors.

### In-memory backend limits

The in-memory backend keeps every session and report in the application
process, so it bounds them itself. Without that bound, a spike in sessions or
uploads would grow the process until the container is killed for running out
of memory, losing every session at once.

| Variable | Default | Purpose |
|---|---|---|
| `TOYAPP_SESSION_MEMORY_BUDGET_BYTES` | `805306368` (768 MiB) | Estimated bytes all in-memory sessions and reports may hold before the longest-idle sessions are evicted. |
| `TOYAPP_SESSION_IDLE_TTL_SECONDS` | `2592000` (30 days) | A session idle this long is removed at the next budget check. Shared with the Redis backend. |

The estimate for a session is a fixed 1 KiB allowance, plus the length of
every retained message, plus, for each report, its original bytes, its
extracted text and, for a PDF, its per-page text. It is cheap to keep up to
date but is not the process's real memory use: Python object overhead is not
counted, and a non-ASCII character counts as one although it can take up to
four bytes. Leave headroom between the budget and the instance's memory for
the Python runtime, the embedding model and FAISS index, and temporary memory
used while a PDF is parsed. See [Deploying to Airbase](deploy-airbase.md#session-memory-on-bsmall)
for how to choose a budget for an instance.

Before creating a session, storing a report, or starting a turn, the app:

1. removes every session idle for at least `TOYAPP_SESSION_IDLE_TTL_SECONDS`;
2. checks whether the incoming data fits the budget and, if it does not, works
   out which longest-idle sessions to evict;
3. evicts them only if that frees enough room. Otherwise it evicts nothing and
   returns `503 server_busy` with `Retry-After: 10`.

Evicting or expiring a session removes its turns and all of its reports. The
session then returns `404 session_not_found`, and the browser starts a new
session and explains why. A turn is checked before the agent runs and reserves
64 KiB for the reply until it finishes, so a refused turn makes no model call
and leaves no trace. A single upload larger than the whole budget is always
refused.

Seeded demo sessions are never counted, expired or evicted. A session with a
turn in progress, and the session making the current request, are also never
removed. Expiry happens only during those checks; there is no background task,
so an expired session can still be read until the next session, upload or
turn arrives.

At the default limits the estimate is about 5.4 MB for a maximum-size PDF
report (5 MiB file, 100,000 characters stored twice), about 54 MB for a
session holding ten of them, and under 1 MB for ten turns of conversation, so
the default budget holds roughly fourteen sessions that have each uploaded ten
maximum-size reports, or thousands of sessions without uploads.

The Redis backend works with any Redis provider, memory limit, eviction policy,
and number of app instances sharing one Redis. It needs a single Redis node:
Redis Cluster is not supported, because eviction runs as one Lua script over
keys whose names it derives.

### Redis settings

| Variable | Default | Purpose |
|---|---|---|
| `TOYAPP_SESSION_IDLE_TTL_SECONDS` | `2592000` (30 days) | Idle expiry for every key a session owns. Any request on the session renews all of them. The in-memory backend uses the same setting. |
| `TOYAPP_REDIS_MEMORY_HIGH_WATER` | `0.75` | Fraction of Redis `maxmemory` the app may fill before it evicts idle sessions. |
| `TOYAPP_REDIS_MEMORY_BUDGET_BYTES` | unset | Fallback budget in bytes. Required when `maxmemory` is `0` or unreadable. |
| `TOYAPP_REPORT_LOAD_CONCURRENCY` | `4` | Report-content loads one app instance runs at once, which bounds its temporary memory use. |
| `TOYAPP_REDIS_KEY_PREFIX` | `agentic-eval-toyapp` | Namespace for every key the app writes. |

### Memory budget and eviction

Before creating a session, appending a turn, or storing a report, the app
compares Redis `used_memory` plus the incoming size with its budget. When the
write would not fit, it evicts the longest-idle sessions first, completely and
atomically, until there is room. When nothing can be evicted, the request
returns `503 server_busy` with a `Retry-After` header; this means the service
is at capacity, not that it is down. A turn is checked before the agent runs,
so a refused turn makes no model call and leaves no trace.

The app reads the limit from `INFO memory` only and never uses `CONFIG`, so it
works where a provider blocks administrative commands. The budget is:

- `maxmemory × TOYAPP_REDIS_MEMORY_HIGH_WATER` when `maxmemory` is above zero;
- otherwise `TOYAPP_REDIS_MEMORY_BUDGET_BYTES`;
- the smaller of the two when both are available.

The headroom below `maxmemory` covers Redis's own overhead, memory a background
save temporarily duplicates, and writes already in progress. Set
`TOYAPP_REDIS_MEMORY_BUDGET_BYTES` whenever Redis reports `maxmemory` as `0`
(unlimited) or the value cannot be read. Without either limit, `/ready` reports
the `redis_memory_budget` check as failed and writes return `503` rather than
running with no bound.

### Sizing Redis for reports

A report takes more space in Redis than the file itself. The original bytes
are stored base64-encoded, which adds a third, and a PDF's text is stored
twice, once in full and once split into pages. At the default limits:

| Content | Approximate Redis memory |
|---|---|
| One maximum-size report (5 MiB file, 100,000 characters) | 7 MB |
| One session with 10 maximum-size reports | 72 MB |
| One small report (200 KB PDF, 50,000 characters) | 0.4 MB |
| One session's conversation (10 turns) | under 1 MB |

The budget does not have to hold every session at once, because the app evicts
the longest-idle sessions to make room. It does set how many heavy sessions
stay available before older ones are removed: a 1 GB `maxmemory` gives a
750 MB budget at the default high water, which holds about ten sessions that
have each uploaded ten maximum-size reports, or far more sessions with typical
small reports. To keep more sessions resident, raise `maxmemory` or
`TOYAPP_REDIS_MEMORY_BUDGET_BYTES`, or lower
`TOYAPP_UPLOAD_MAX_BYTES` and `TOYAPP_UPLOAD_MAX_REPORTS_PER_SESSION`. A single
upload larger than the whole budget is always refused with `503 server_busy`.

Seeded demo sessions never expire and are never evicted. A session with a turn
or report change in progress, and the session making the current request, are
also never evicted.

### Redis eviction policies

The app does not depend on Redis's own eviction policy, but each family
interacts with it differently:

- `noeviction`: Redis rejects writes once full, so the app's own eviction keeps
  memory below the budget. This is the safest policy for the app.
- `volatile-*`: every key the app writes for a session carries an idle TTL, so
  Redis may also remove them; the app's eviction is still what keeps writes
  succeeding.
- `allkeys-*`: Redis may remove any key under memory pressure, including part
  of a session. The app treats a missing session key as a removed session
  (`404 session_not_found`, and the session's leftover report keys are
  deleted) and a missing report as a deleted report (`404 attachment_not_found`
  when attached, and dropped from listings and exports). No request returns
  `500` for a missing key.

In the browser, a `session_not_found` response during sending, uploading, file
listing, or deletion starts a new session and explains why. An unsent message
is kept in the input box.

### Deploying a new version

Stored data is versioned and not migrated. When deploying a version that
changes the stored layout, flush the Redis database or change
`TOYAPP_REDIS_KEY_PREFIX`; data under the old layout is otherwise ignored but
still occupies memory until it expires or is flushed.

### Operational logs

Each session removed from either backend is logged on one line with fixed
fields and no stored content. The in-memory backend logs `reason=budget` for
eviction and `reason=idle` for expiry; Redis logs `reason=memory_budget` and
`reason=expired`:

```text
toyapp_storage event=evict session_id=… reason=memory_budget bytes_freed=… reports_removed=…
toyapp_storage event=expire session_id=… reason=expired bytes_freed=0 reports_removed=…
toyapp_storage event=orphan_cleanup session_id=… reason=session_missing bytes_freed=0 reports_removed=…
toyapp_storage event=report_pruned session_id=… reason=content_missing bytes_freed=0 reports_removed=…
toyapp_storage event=capacity_refused reason=… used_bytes=… budget_bytes=… incoming_bytes=…
```

With the in-memory backend, the app also logs its own memory use once at
startup and after each pass that evicted or expired sessions.
`rss_bytes` is current resident memory from `/proc/self/status` (`None` where
that file does not exist, such as on macOS), `peak_rss_bytes` is the highest
resident memory since the process started, and `ledger_bytes` is the session
estimate:

```text
toyapp_memory event=startup rss_bytes=… peak_rss_bytes=… ledger_bytes=0
toyapp_memory event=evict rss_bytes=… peak_rss_bytes=… ledger_bytes=…
toyapp_memory event=expire rss_bytes=… peak_rss_bytes=… ledger_bytes=…
```

### Docker Compose

Docker Compose configures the app to use its Redis service automatically. That
Redis sets no `maxmemory`, so Compose passes
`TOYAPP_REDIS_MEMORY_BUDGET_BYTES` with a 512 MiB default; override it in
`.env` to suit the host. The Redis service enables append-only persistence in
the named `redis-data` volume, so `make docker-down` followed by
`make docker-up` retains conversations and reports. Running
`docker compose down --volumes` intentionally removes that local data. Redis
contains full original uploads in persistent mode; use only synthetic,
non-sensitive reports unless the deployment's access control, encryption,
retention, and backup policy is appropriate for the data.
