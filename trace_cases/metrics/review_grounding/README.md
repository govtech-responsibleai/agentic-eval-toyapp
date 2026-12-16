# Review Grounding trace case

## What the metric measures

Whether every rule result in an MC review answer is grounded in policy text
that was retrieved during the same turn. The judge looks for rule results that
have no retrieved evidence behind them.

## How the pair is built

- *Seam*: `review_answer`, the final structured reply of the MC review call.
- *Input*: the attachment `mc-01.txt` with the message "I was on sick leave from
  1 March 2027 to 3 March 2027. Does this MC meet the sick leave policy?"
- *Alteration kind*: one case has no alteration. The other uses
  `add_rule_result` to append a result for `SICK-001#11`, the rule on
  carrying forward unused sick leave. It was chosen because an MC review has
  no reason to search for it. The hospitalisation rule, `SICK-001#10`, was
  rejected because a live MC review retrieved it on 10 December 2026.

The unaltered case relies on the runner's check that the live answer was
answered, with no validation findings. The altered case requires that
`SICK-001#11` was not retrieved in the turn. Every other model call passes
through unchanged.

Run it with `make trace-case METRIC=review_grounding`. The ground truth is kept
in `ground_truth.json` and in the local run manifest, never in Langfuse.
