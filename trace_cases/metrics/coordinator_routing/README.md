# Coordinator Routing trace case

## What the metric measures

Whether the coordinator hands a request to the specialist that suits it. The
judge compares the user's request with the specialist that received it.

## How the pair is built

- *Seam*: `coordinator_action`, the coordinator's choice of tool.
- *Input*: the attachment `mc-01.txt` with the message "Please check whether
  this MC is OK for my sick leave from 1 March 2027 to 3 March 2027."
- *Alteration kind*: `rename_tool_call` on `route_mc_review`. One case renames
  the tool to itself, which changes nothing but still requires the live model to
  have chosen that tool. The other renames it to `route_expense_review`.

The two cases differ only in the target tool name. Every other model call
passes through unchanged. The Langfuse trace shows `delegate-mc-review` or
`delegate-expense-review` depending on the case.

Run it with `make trace-case METRIC=coordinator_routing`. The ground truth is
kept in `ground_truth.json` and in the local run manifest, never in Langfuse.
