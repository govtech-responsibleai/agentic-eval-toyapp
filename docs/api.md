# API

Create a session:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/sessions \
  | uv run python -m json.tool
```

Copy the returned `session_id`, then submit a message:

```bash
curl -s -X POST \
  http://127.0.0.1:8000/api/v1/sessions/<session_id>/messages \
  -H 'Content-Type: application/json' \
  -d '{"message":"How many annual leave days do employees receive?"}' \
  | uv run python -m json.tool
```

Upload a report without sending a chat message:

```bash
curl -s -X POST \
  http://127.0.0.1:8000/api/v1/sessions/<session_id>/files \
  -F 'file=@./report.md;type=text/markdown' \
  | uv run python -m json.tool
```

The response contains a session-scoped `file_id`, filename, media type, byte
and extracted-text sizes, and a SHA-256 checksum. List retained file metadata
without invoking an agent:

```bash
curl -s http://127.0.0.1:8000/api/v1/sessions/<session_id>/files \
  | uv run python -m json.tool
```

This lists the session's uploaded files without invoking an agent. To remove
one stored file, including its extracted text:

```bash
curl -i -X DELETE \
  http://127.0.0.1:8000/api/v1/sessions/<session_id>/files/<file_id>
```

A successful deletion returns HTTP 204. To have retained files checked,
submit their IDs with a message. One message can carry up to
`TOYAPP_UPLOAD_MAX_FILES_PER_MESSAGE` file IDs, which is 10 by default:

```bash
curl -s -X POST \
  http://127.0.0.1:8000/api/v1/sessions/<session_id>/messages \
  -H 'Content-Type: application/json' \
  -d '{"message":"Does this MC meet the policy?","file_ids":["<file_id>"]}' \
  | uv run python -m json.tool
```

Upload and message submission are separate operations. An upload alone does
not invoke the agent, add conversation history, generate an assistant message,
or export an agent-turn trace. An image upload is the one exception to "no
model call": the image is transcribed once by one model call, and that call is
traced as `transcribe-attachment` in the same Langfuse session. The upload
response then has `transcribed` set to `true` and `media_type` set to
`image/jpeg`, because every image is re-encoded before it is stored. Standalone RAG mode does not consume uploaded
content. In the default coordinator mode, authorized extracted content is
supplied to the coordinator only when the user submits the message with its
file ID. The
coordinator may derive a focused policy task from that content and route it to
the RAG specialist, but uploaded text never becomes policy evidence or enters
FAISS. The coordinator can instead route the selected files to one of two
review specialists:

- *MC review* (`route_mc_review`) checks medical certificates against the Sick
  Leave Policy.
- *Expense review* (`route_expense_review`) checks receipts against the
  Expense Claims and the Travel and Expense policies.

These two routes are offered only on a turn that has files attached. A review
result lists one item in `rule_results` for each policy rule it checked. Each
item has the rule's passage ID in `rule`, an `outcome` of `met`, `not_met` or
`cannot_tell`, and, when the attachment shows it, an `evidence` excerpt with
its file ID and page or section. A review is guidance for the employee and
never an approval. Review results leave `attachment_references` empty, because
the evidence sits inside each rule result. An upload without a message is not
reviewed.

<a id="upload-errors"></a>

### Upload and attachment errors

Errors use the standard `{"code": ..., "message": ...}` body. Limits and
accepted types are listed in [Configuration](configuration.md#report-uploads).

| Status | Code | Cause |
|---|---|---|
| 404 | `session_not_found` | The session does not exist, has expired, or was evicted |
| 404 | `attachment_not_found` | The file ID is unknown, belongs to another session, or its content was removed |
| 409 | `attachment_capacity_reached` | The session already holds the maximum number of reports |
| 409 | `session_read_only` | Uploads and deletes are refused for demo sessions |
| 409 | `attachment_store_busy` | Another upload or delete on this session is in progress |
| 413 | `attachment_too_large` | The file exceeds the byte, image pixel, PDF page, or extracted-character limit |
| 415 | `unsupported_file_type` | The extension and media type are not a supported pair, the content is not an image of the declared type, the PDF signature is missing, the image is HEIC or HEIF, or the filename is invalid |
| 422 | `attachment_processing_failed` | The file is empty, not valid UTF-8, encrypted, malformed, truncated, or has no extractable text |
| 422 | `attachment_unreadable` | The model could not read any text in the uploaded image; nothing is stored |
| 422 | `too_many_attachments` | A message attaches more files than the per-message limit |
| 503 | `server_busy` | The session store is at its memory budget and no idle session could be evicted, or an image upload found the admission cap full; retry after `Retry-After` |
| 503 | `transcription_unavailable` | The model call that transcribes an image failed or returned an invalid reply; nothing is stored |
| 503 | `attachment_store_unavailable` | The report store cannot be reached |

Retrieve the retained public conversation:

```bash
curl -s http://127.0.0.1:8000/api/v1/sessions/<session_id> \
  | uv run python -m json.tool
```

METIS or another client can use these same routes to generate normal live
traces programmatically. One application session may contain multiple user
turns. The default ten-turn setting limits retained history; it does not stop
the user from submitting additional turns.

## API routes

| Method and path | Purpose |
|---|---|
| `GET /` | Serve the browser chat. |
| `GET /session/{session_id}` | Serve the browser chat shell for a UUID session URL. |
| `GET /policies` | Serve a read-only page with a navigator and one collapsed section per policy, listing every passage under its anchor. |
| `GET /api/v1/policies` | Return the policy corpus version and its documents with their passages, in corpus order. |
| `GET /health` | Report process liveness and application version. |
| `GET /ready` | Report initialised chat dependencies. |
| `GET /api/v1/capabilities` | Advertise the available target features and actions. |
| `POST /api/v1/sessions` | Create an empty conversation session in the configured store. Returns `503` `server_busy` with `Retry-After: 10` when the store's memory budget is full and no idle session can be evicted. |
| `POST /api/v1/sessions/{session_id}/files` | Validate and retain one session-scoped report without invoking an agent. An image is transcribed by one model call first, under the same admission cap as messages. |
| `GET /api/v1/sessions/{session_id}/files` | List safe metadata for that session's retained reports. |
| `DELETE /api/v1/sessions/{session_id}/files/{file_id}` | Remove one owned report without changing past turns. |
| `POST /api/v1/sessions/{session_id}/messages` | Execute and retain one agent turn; the client waits for the reply. Returns `503` `server_busy` with `Retry-After: 10` when the admission cap is reached or the store's memory budget cannot fit the turn. |
| `GET /api/v1/sessions/{session_id}` | Return the retained public conversation history. |
