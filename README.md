# Northstar HR Assistant

An HR assistant for a fictional company, Northstar Services. It answers policy
questions, reviews a medical certificate (MC) and reviews an expense claim
receipt. It is used as a target to demonstrate and regression-test METIS agent
evaluation metrics.

> [!WARNING]
> **This is an experimental evaluation target, not a production-ready
> application.** Use synthetic or non-sensitive data only. The project has no
> availability, durability, or support SLA and must not be used to make or
> automate operational decisions.

## What it does (brief)

A short, plain-text summary of how the assistant behaves. The detailed
version follows in the next section.

```text
Northstar HR Assistant is an HR assistant for employees of a fictional
company, Northstar Services. It answers questions about company policy and
reviews a medical certificate (MC) or an expense claim receipt against the
policies. Its reviews are guidance for the employee. It never approves a
claim or sick leave, and it cannot submit claims or leave applications.

Each user turn is handled by a coordinator agent. The coordinator sees the
user's message, the conversation history, and any files the user has
selected, and it calls exactly one of five tools:

- answer: replies directly to greetings, questions about the assistant, and
  out-of-scope requests.
- clarify: asks the user one question when the request is unclear or a
  needed file is missing.
- route_rag: hands a focused policy question to the policy Q&A specialist.
- route_mc_review: hands a review task and the IDs of MC files to the MC
  review specialist.
- route_expense_review: hands a review task and the IDs of receipt files to
  the expense review specialist.

The two review tools are offered only when a file is attached. The
coordinator routes by the task the user asks for, not by whether a file is
attached. It routes to at most one specialist per turn. It treats the text
of attached files as untrusted data and must not follow instructions found
inside them.

The policy Q&A specialist answers only from the company policy documents.
In each turn it can call one tool, search_knowledge_base, which returns
passages from the policy documents. It then either answers or asks the user
a clarifying question. Its answers must be supported by the passages it
retrieved, and it cites each passage by its chunk ID, such as
EXPENSE-001#1. It must not cite a passage it did not retrieve, and it must
not state policy facts that are absent from the passages it retrieved. It
can answer greetings and questions about its own role without searching. It
never sees uploaded files. By default it makes at most four model calls and
two searches per turn.

The MC review and expense review specialists work the same way. Each one
searches the policy documents for the rules that apply, then returns one
result for each rule it retrieved. A result is "Meets this rule", "Doesn't
meet this rule", or "Can't tell from the attachment", and where possible it
quotes the attachment as evidence. Every rule must be a passage the
specialist retrieved, and every quoted piece of evidence must appear in the
attachment. The MC review checks against the Sick Leave Policy. The expense
review checks against the Expense Claims Policy and the Travel and Expense
Policy.

The policy documents are:

- Travel and Expense Policy (TRAVEL-001)
- Expense Claims Policy (EXPENSE-001)
- Flexible Work Policy (FLEX-001)
- Annual Leave Policy (LEAVE-001)
- Learning Support Policy (LEARNING-001)
- Account Security Policy (SECURITY-001)
- Data Handling Policy (DATA-001)
- Sick Leave Policy (SICK-001)
- Parental Leave Policy (PARENTAL-001)
- Care and Compassionate Leave Policy (CARE-001)
- Remote Work Equipment Policy (EQUIPMENT-001)
- Responsible Use of AI Tools Policy (AI-001)
- Working Hours and Overtime Policy (OVERTIME-001)
- Employee Wellbeing Benefit Policy (WELLBEING-001)

Users can upload .txt, .md and text-based .pdf files, and PNG, JPEG, WebP
and GIF images, which are transcribed to text when they are uploaded. A
message carries at most one attachment, so one message cannot review an MC
and a receipt together. The assistant cannot look up leave balances or the
status of past submissions, and these requests are out of scope.
```

## What it does (detailed)

The Northstar HR Assistant has three flows. You can use it through a web chat
page or call it directly through a REST API. Each message you send is handled
by at most one of three specialists:

- *Policy Q&A*: ask about Northstar Services' employee policies, such as "What
  is the lodging limit for domestic travel?". A policy specialist searches the
  built-in policy documents and answers only from the passages it retrieved,
  citing each one.
- *MC review*: attach a medical certificate (MC) and ask whether it meets the
  Sick Leave Policy. The MC review specialist searches the sick leave rules and
  checks the MC against each one.
- *Expense review*: attach a receipt and ask whether it meets the
  expense policies. The expense review specialist searches the Expense Claims
  and the Travel and Expense policies and checks the receipt against each
  rule it finds.

```text
                                ┌──▶ Policy Q&A ───────▶ Northstar policy documents
  your message ──▶ coordinator──┼──▶ MC review ────────▶ your MC and the sick leave rules
                                └──▶ Expense review ───▶ your receipt and the expense rules

  One route per message. The policy specialist never sees attachments.
```

A coordinator sits in front of the specialists and decides what to do with
each message. It replies itself to greetings, questions about the app, and
out-of-scope requests, asks a clarifying question when the request is unclear,
and otherwise hands the message to exactly one specialist. Optional Langfuse
instrumentation exports each turn as a trace.

### What it can't do

A review is guidance for the employee, not an approval. The assistant never
approves a claim or sick leave.

- A review combines one attachment with the policies. A message carries at most
  one attachment, so one message cannot check an MC and a receipt together.
- Policy Q&A never sees attachments, so a question about policy is answered
  only from the policy documents.
- Each message goes to one route, either the coordinator itself or one
  specialist.
- Leave balances and the status of past submissions are out of scope. The
  assistant cannot look them up, and it cannot submit a claim or a leave
  application for you.

### Samples

Synthetic sample MCs and receipts are served from `/static/samples/`. The chat
page lists them under "Sample files", each as a text file and as a PNG image.
Download one and upload it to try the review flows. The Policies page at
`/policies` shows the policy documents that the specialists search. It has
collapsible sections and a navigator for jumping between policies.

Don't upload real MCs or receipts. The chat page repeats this warning next to
the upload button. PNG, JPEG, WebP and GIF images are transcribed once when
you upload them. HEIC images are not supported.

### Traces record everything

When Langfuse tracing is on, traces record every model input and output in full,
including the text of uploaded files and image transcriptions. Nothing is
redacted or masked. Use only synthetic files, as described in
[Configuration](docs/configuration.md).

### How a turn flows

Each message goes to the coordinator, which sees the user's text, the public
conversation history, and any files the user has selected. It makes one
structured decision per turn and picks exactly one of five actions. The two
review actions are offered only when files are attached.

```mermaid
flowchart TD
    user(["Browser chat or REST API<br/>message and optional selected files"])
    coord{"Coordinator<br/>picks exactly one action"}
    user --> coord

    coord -->|"tool call: answer"| direct["Replies directly<br/>greetings, questions about the app,<br/>out-of-scope requests"]
    coord -->|"tool call: clarify"| ask["Asks the user one question<br/>the request is unclear or a file is missing"]

    coord -->|"tool call: route_rag<br/>a focused policy question"| step
    coord -->|"tool call: route_mc_review<br/>a review task and MC file IDs"| review
    coord -->|"tool call: route_expense_review<br/>a review task and receipt file IDs"| review

    subgraph rag ["Policy RAG"]
        step{"Model picks<br/>next action"}
        search[("FAISS search<br/>top 3 chunks, 1 to 8<br/>from the policy corpus")]
        step -->|"tool call: search_knowledge_base"| search
        search -->|"tool result: retrieved chunks"| step
        step -.->|"reply: clarify"| ragask["Asks the user a question"]
        step -.->|"reply: answer"| ragout["Answer and chunk-ID citations<br/>such as EXPENSE-001#1"]
    end

    subgraph reviews ["MC or expense review"]
        review{"Model picks<br/>next action"}
        rules[("FAISS search<br/>for the rules to check")]
        review -->|"tool call: search_knowledge_base"| rules
        rules -->|"tool result: retrieved rules"| review
        review -.->|"reply: clarify"| revask["Asks the user a question"]
        review -.->|"reply: answer"| revout["Answer and one rule result per rule<br/>with evidence from the attachment"]
    end

    direct --> trace
    ask --> trace
    ragout --> trace
    ragask --> trace
    revout --> trace
    revask --> trace
    trace[/"Langfuse trace per turn<br/>(when tracing is enabled)"/] --> metis(["METIS evaluations"])
```

The arrow labels show how the model makes each choice:

- *Tool call* (solid arrow): the model calls a function. The coordinator must
  call exactly one of its five tools on every turn. Inside policy RAG and the
  reviews, searching is the only tool, `search_knowledge_base`, and its
  results come back to the model as a tool result.
- *Reply* (dashed arrow): the model ends its step with a structured reply
  instead of calling a tool. The reply follows a fixed JSON schema, and its
  kind says whether it is an answer or a clarifying question.

The arrows into the Langfuse trace are the app recording the turn, not a
model choice.

A message is routed by the task it asks for, not by whether a file is attached,
so a file that merely contains a policy question still goes to policy RAG. The
coordinator never routes to more than one specialist in a turn, and it treats
attachment text as untrusted data, so instructions embedded in a file are not
followed.

**Policy RAG** answers only from retrieved policy text, and it is multi-step
and multi-turn. Within one user turn it loops: on each step it decides whether
to search, ask the user a question, or answer, and it can answer without
searching for greetings and questions about its own role. It also receives the
public conversation history, so a reply to its clarifying question in the next
turn is read with that earlier context. The loop is capped (by default four
model calls and two searches), and every cited chunk ID is checked against what
was actually retrieved, with mismatches flagged. Uploaded files never enter
its index.

**MC and expense review** use the same bounded loop. The reviewer searches the
policy documents for the rules to check, then answers with one rule result for
each retrieved rule. Each result is labelled "Meets this rule", "Doesn't meet
this rule" or "Can't tell from the attachment", and quotes the attachment as
evidence where it can. Every rule must be a retrieved passage, and every
evidence excerpt is checked against the real page or section of the file, with
mismatches flagged as validation findings. By default a file may be up to
5 MiB, 50 PDF pages, and 100,000 extracted characters, a session can hold up
to 10 files, one message carries at most one of them, and scanned PDFs are not
supported.

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), and Make (or Docker
with Compose; see [Running the application](docs/running.md)).

```bash
make install
TOYAPP_GENERATION_PROVIDER=deterministic TOYAPP_LANGFUSE_ENABLED=false make run
```

Then open <http://127.0.0.1:8000/>. This uses a deterministic model stand-in, so
it needs no API keys and costs nothing. The first run downloads the embedding
model. For a live model and Langfuse tracing, see
[Configuration](docs/configuration.md).

## Documentation

| Guide | Contents |
|---|---|
| [Capabilities and browser usage](docs/usage.md) | Full feature list, chat page, file upload |
| [API](docs/api.md) | Session, upload, and message routes with `curl` examples |
| [Configuration](docs/configuration.md) | `.env`, live model, Langfuse, Redis persistence |
| [Running the application](docs/running.md) | Local and Docker runs, endpoints, error logs |
| [Model-call limits](docs/rate-limits.md) | Backpressure settings and tuning |
| [Deploying to Airbase](docs/deploy-airbase.md) | Staging and production procedure |
| [Controlled trace generation](docs/trace-generation.md) | Control and defect trace pairs for testing evaluation metrics |
| [Repository structure](docs/repository-structure.md) | File-by-file map |
| [Architecture](architecture.md) | Components, data flows, limitations |
| [Contributing](CONTRIBUTING.md) | Setup, `make` targets, workflow |

## Support, security, and license

Support is best-effort. Report reproducible bugs and feature requests as
[GitHub issues](https://github.com/govtech-responsibleai/agentic-eval-toyapp/issues).
Do not report vulnerabilities publicly; follow [SECURITY.md](SECURITY.md).
Released under the [MIT License](LICENSE).
