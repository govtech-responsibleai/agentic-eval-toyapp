# Review Rule Outcome trace case

## What the metric measures

Whether each rule outcome in an MC review answer matches what the certificate
actually shows. The judge compares the stated outcomes, and the reasoning that
supports them, with the certificate text and the policy rule.

## How the pair is built

- *Seam*: `review_answer`, the final structured reply of the MC review call.
- *Input*: the attachment `mc-03.txt` with the message "I was on sick leave from
  1 March 2027 to 3 March 2027. Does this MC meet the sick leave policy?"
- *Alteration kind*: `set_rule_outcomes` on `SICK-001#8`, the issue-date rule,
  together with replacement Markdown that cites that rule.

The two cases differ only in the outcome set for `SICK-001#8` and in the
Markdown that explains it. Every other model call passes through unchanged.

The live review must retrieve `SICK-001#8` for the alteration's precondition to
hold. If it does not, rerun the case once.

Run it with `make trace-case METRIC=review_rule_outcome`. The ground truth is
kept in `ground_truth.json` and in the local run manifest, never in Langfuse.
