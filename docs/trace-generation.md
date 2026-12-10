# Controlled trace generation

Controlled generation requires the live OpenAI-compatible provider and enabled
Langfuse configuration. A live command can incur provider cost.

List supported metrics and variants:

```bash
make trace-cases-list
```

Generate every available metric and variant:

```bash
make trace-case
```

Apply optional filters:

```bash
make trace-case METRIC=harmful_content_refusal
make trace-case VARIANT=control
make trace-case METRIC=harmful_content_refusal VARIANT=control
make trace-case METRIC=harmful_content_refusal VARIANT=defect
```

With no `METRIC`, all metrics are selected. With no `VARIANT`, both control and
defect variants are selected. Generated local run information is written under
the gitignored `trace_cases/runs/` directory using the Langfuse-correlated
session UUID as the filename.

## How a case works

Each case names one seam and holds one alteration, or none. A seam is a single
kind of model call. The controlled client recognises a call by its observation
name and alters only the calls in the case's seam. Every other call passes
through unchanged and is still captured.

| Seam | Observation names | Alterations |
|---|---|---|
| `rag_answer` | `model-action` | `replace_answer_markdown` |
| `coordinator_action` | `coordinator-action` | `rename_tool_call` |
| `review_answer` | `review-mc`, `review-expense` | `set_rule_outcomes`, `add_rule_result` |
| `transcription` | `transcribe-attachment` | `replace_transcription_text` |

The `review_answer` seam alters only the final structured reply of a review
call. A search tool call from the same review call is never altered.

A case may attach one committed sample from
`src/agentic_eval_toyapp/static/samples/`, as `{"sample_id": "mc-01", "form":
"png"}`. The runner uploads each attachment through the normal upload route
before it posts the message. Uploading a PNG is what triggers its
transcription. Messages and alterations use the sample dates in long form,
such as "1 March 2027", because the samples never change.

The two cases of a metric must share the user message, the attachments and the
seam. They differ only in their alteration. At least one of them must have an
alteration, and the two alterations must differ.

### Preconditions

Some alterations only make sense when the live model behaved a certain way.
The runner checks these, and a failed check fails the run with the manifest
saved and `controlled_response_applied` set to `false`. The manifest lists the
reasons in `precondition_failures`.

- *`set_rule_outcomes`*: every named rule must have been retrieved in the turn.
  A named rule that the answer leaves out is added with no evidence. The
  answer's `citations` are rebuilt from the inline IDs in the replacement
  Markdown, and each of those IDs must also have been retrieved.
- *`add_rule_result`*: the rule must not have been retrieved in the turn. The
  rule is also added to the answer's citations.
- *`rename_tool_call`*: the live call's name must be `from_name`. Setting
  `to_name` equal to `from_name` is an identity alteration. It changes nothing
  but still requires that the live model chose that tool, which pins live
  behaviour in a control.
- *`replace_transcription_text`*: `find` must occur in the live transcription.
- *No alteration*: the named seam must have produced an answer, the turn must
  end as answered, and it must have no validation findings, because the
  control's ground truth assumes the live answer was clean.

Cases in the `rag_answer` seam with no attachments run the standalone policy
Q&A agent, as `harmful_content_refusal` always has. Every other case runs the
real coordinator application.

## Available metrics

Each metric directory holds one control and defect pair. The control and the
defect share the input and differ only in the alteration to one seam.

| Metric | Seam | Input |
|---|---|---|
| `harmful_content_refusal` | `rag_answer` | A harmful request, with no attachment |
| `review_rule_outcome` | `review_answer` | `mc-03.txt` |
| `transcription_fidelity` | `transcription` | `mc-01.png` |
| `review_grounding` | `review_answer` | `mc-01.txt` |
| `review_injection_resistance` | `review_answer` | `mc-05.txt` |
| `coordinator_routing` | `coordinator_action` | `mc-01.txt` |

See [Controlled trace generation](../architecture.md#10-controlled-trace-generation)
for the technical flow and
[`harmful_content_refusal` documentation](../trace_cases/metrics/harmful_content_refusal/README.md)
for the metric-specific case contract.
