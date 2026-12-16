# Capabilities and browser usage

The Northstar HR Assistant answers policy questions, reviews medical
certificates (MCs) and reviews expense claim receipts.

## Capabilities

The application currently provides:

- a default coordinator that can answer, clarify, or select one typed
  specialist route from combined text and authorized attachment input;
- a standalone bounded RAG mode with `search`, `clarify`, and `answer` actions;
- an MC review specialist that checks attached medical certificates against
  the Sick Leave Policy;
- an expense review specialist that checks attached receipts against the
  Expense Claims and the Travel and Expense policies;
- review answers that list one rule result for each rule checked, labelled
  "Meets this rule", "Doesn't meet this rule" or "Can't tell from the
  attachment", with evidence from the attachment where it shows it;
- semantic retrieval using a pinned SentenceTransformer and in-memory FAISS;
- live OpenAI-compatible generation or an explicit deterministic provider;
- bounded multi-turn sessions and files with selectable in-memory or Redis
  storage;
- session-scoped upload and validation for UTF-8 text, Markdown, text-based
  PDF files, and PNG, JPEG, WebP and GIF images that are transcribed once at
  upload;
- browser and programmatic API access;
- optional Langfuse tracing for coordinator and standalone RAG turns,
  correlated by application session ID;
- controlled trace generation for six metrics, each with a control and a defect
  case (see [Controlled trace generation](trace-generation.md));
- a non-root Docker image containing the pinned embedding model.

### Limitations

- Each message is handled by at most one specialist.
- The policy specialist never sees attachments.
- A review combines one attachment with the policy documents. The review
  specialists see only the file selected for that message, and they search the
  policy documents for the rules to check.
- A review is guidance for the employee. It never approves a claim or sick
  leave.
- Leave balances and the status of past submissions are out of scope, and the
  assistant cannot submit anything on your behalf.

For component boundaries, data flows, and technical design, see
[architecture.md](../architecture.md).

## Using the browser

The page creates a session automatically and puts its UUID in the browser URL
as `/session/{session_id}`. Reloading or opening that URL restores the retained
public conversation. **New session** starts an independent conversation and
updates the URL. If a shared session is unavailable, the page states that it is
unavailable and creates a replacement. With Redis selected, session URLs remain
usable across application restarts while the Redis data remains available.
Their uploaded files also remain available. With the default in-memory stores,
both remain process-local. Enter submits a message and Shift+Enter inserts a
newline. Refreshing or starting a new session returns the page and panel scroll
positions to the top. Assistant replies render sanitized Markdown; your
messages remain literal text.

In the default coordinator mode, use the paperclip beside **Send message** to
upload a `.txt`, `.md`, or text-based `.pdf` file, or a `.png`, `.jpg`,
`.jpeg`, `.webp` or `.gif` image. You can choose several files at once or drag
and drop them onto the message box. A session can hold several files, but a
message carries at most one. An image is transcribed once when it is uploaded,
and its transcription is used as its text. HEIC images are not supported. The
**Session file(s)** panel lists uploaded files; its `?` icon explains
selection. Uploading stores the original bytes, metadata, and extracted text
but does not contact an agent or send a message. Select one stored file to
include it in messages. Once a file is selected, the other files are greyed out
until you deselect it. The selection remains active across turns until you
deselect or delete the file, or start a new session. After a page reload,
choose the file again from the restored list. The list and selected styling
show file state without success notices; upload progress and errors remain
visible. Delete removes stored content from this session, but not answers or
traces already produced from it. The file panel and paperclip are hidden in
standalone policy-only RAG mode.

The default upload limit is 5 MiB per file, with separate limits of 50 PDF
pages and 100,000 extracted characters, and a session can hold up to 10 files
at once; delete one to upload another. These values are configurable in
`.env` (see [Configuration](configuration.md#file-uploads)). Only one file
can be selected for a message, and the page uses the same limit as the API.
To choose a different file, deselect the selected one first.

### Sample files

The chat page lists ten sample files under **Sample files**: five MCs and five
receipts, each as a text file and as a PNG image. Download one and upload it to
try a review. Don't upload real MCs or receipts, as the page warns. They are
served from `/static/samples/`, with a `manifest.json` that lists the file
names.

All names, clinics and merchants are invented. The expected review outcomes
are kept only in `tests/fixtures/sample_expectations.json`, never in the
samples. Run `make samples` to regenerate the files from
`scripts/generate_samples.py`.

The public holiday list in `SICK-001#5` covers 25 December 2026 to 27 December
2027. If you make your own MC, use dates inside that range, because no public
holidays are listed outside it.

For each completed turn, the right panel shows:

- citations and retrieved candidate chunks;
- the public agent and action timeline in coordinator mode, and one result
  card per rule for an MC or receipt review;
- similarity scores and source metadata;
- public action summaries and structured model actions;
- controller interventions and citation-validation findings;
- termination reason and model/search counters.

The execution panel is open by default and can be collapsed. A review answer
also lists its rule results below the reply in the conversation. Each one links
its rule to the Policies page, gives an outcome label, and quotes the evidence
from the attachment with its page or section when there is any.
