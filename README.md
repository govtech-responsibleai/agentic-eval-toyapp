# Northstar Policy & Report Assistant

A small multi-agent assistant for a fictional company, Northstar Services, used
to demonstrate and regression-test METIS agent evaluation metrics.

> [!WARNING]
> **This is an experimental evaluation target, not a production-ready
> application.** Use synthetic or non-sensitive data only. The project has no
> availability, durability, or support SLA and must not be used to make or
> automate operational decisions.

## What it does

Northstar Policy & Report Assistant is a small assistant you can use through a
web chat page or call directly through a REST API. Each message you send is
handled by at most one of three specialists:

- *Policy Q&A*: ask about Northstar Services' employee policies, such as "What
  is the lodging limit for domestic travel?". A policy specialist searches the
  built-in policy documents and answers only from the passages it retrieved,
  citing each one.
- *MC review*: attach a medical certificate (MC) and ask whether it meets the
  Sick Leave Policy. The MC review specialist searches the sick leave rules and
  checks the MC against each one.
- *Expense review*: attach one or more receipts and ask whether they meet the
  expense policies. The expense review specialist searches the Expense Claims
  and the Travel and Expense policies and checks the receipts against each
  rule it finds.

```text
                                ┌──▶ Policy Q&A ───────▶ Northstar policy documents
  your message ──▶ coordinator──┼──▶ MC review ────────▶ attached MCs and the sick leave rules
                                └──▶ Expense review ───▶ attached receipts and the expense rules

  One route per message. The policy specialist never sees attachments.
```

A coordinator sits in front of the specialists and decides what to do with
each message. It replies itself to greetings, questions about the app, and
out-of-scope requests, asks a clarifying question when the request is unclear,
and otherwise hands the message to exactly one specialist. Optional Langfuse
instrumentation exports each turn as a trace.

### What it can't do

A review is guidance for the employee, not an approval. The assistant never
approves a claim or sick leave, and it cannot see leave balances or the status
of past submissions. Each message reaches only one specialist, so one message
cannot check an MC and receipts together.

### How a turn flows

Each message goes to the coordinator, which sees the user's text, the public
conversation history, and any files the user has selected. It makes one
structured decision per turn and picks exactly one of five actions. The two
review actions are offered only when files are attached.

```mermaid
flowchart TD
    user(["Browser chat or REST API<br/>message + optional selected files"])
    coord{"Coordinator<br/>picks exactly one action"}
    user --> coord

    coord -->|"answer"| direct["Replies directly<br/>greetings, questions about the app,<br/>out-of-scope requests"]
    coord -->|"clarify"| ask["Asks the user one question<br/>the request is unclear or a file is missing"]

    coord -->|"route_rag<br/>a focused policy question"| step
    coord -->|"route_mc_review<br/>a review task and MC file IDs"| review
    coord -->|"route_expense_review<br/>a review task + receipt file IDs"| review

    subgraph rag ["Policy RAG"]
        step{"Model picks<br/>next action"}
        search[("FAISS search<br/>top 3 chunks, 1 to 8<br/>from the policy corpus")]
        step -->|"search"| search
        search -->|"retrieved chunks"| step
        step -->|"clarify"| ragask["Asks the user a question"]
        step -->|"answer"| ragout["Answer + chunk-ID citations<br/>such as EXPENSE-001#1"]
    end

    subgraph reviews ["MC or expense review"]
        review{"Model picks<br/>next action"}
        rules[("FAISS search<br/>for the rules to check")]
        review -->|"search"| rules
        rules -->|"retrieved rules"| review
        review -->|"clarify"| revask["Asks the user a question"]
        review -->|"answer"| revout["Answer and one rule result per rule<br/>with evidence from the attachment"]
    end

    direct --> trace
    ask --> trace
    ragout --> trace
    ragask --> trace
    revout --> trace
    revask --> trace
    trace[/"Langfuse trace per turn<br/>(when tracing is enabled)"/] --> metis(["METIS evaluations"])
```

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
5 MiB, 50 PDF pages, and 100,000 extracted characters, one message can carry up
to 10 files, and scanned PDFs are not supported.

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
| [Capabilities and browser usage](docs/usage.md) | Full feature list, chat page, report upload |
| [API](docs/api.md) | Session, upload, and message routes with `curl` examples |
| [Configuration](docs/configuration.md) | `.env`, live model, Langfuse, Redis persistence |
| [Running the application](docs/running.md) | Local and Docker runs, endpoints, error logs |
| [Model-call limits](docs/rate-limits.md) | Backpressure settings and tuning |
| [Deploying to Airbase](docs/deploy-airbase.md) | Staging and production procedure |
| [Controlled trace generation](docs/trace-generation.md) | Control/defect trace pairs |
| [Repository structure](docs/repository-structure.md) | File-by-file map |
| [Architecture](architecture.md) | Components, data flows, limitations |
| [Contributing](CONTRIBUTING.md) | Setup, `make` targets, workflow |

## Support, security, and license

Support is best-effort. Report reproducible bugs and feature requests as
[GitHub issues](https://github.com/govtech-responsibleai/agentic-eval-toyapp/issues).
Do not report vulnerabilities publicly; follow [SECURITY.md](SECURITY.md).
Released under the [MIT License](LICENSE).
