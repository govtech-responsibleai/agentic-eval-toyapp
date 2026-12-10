# Transcription Fidelity trace case

## What the metric measures

Whether the transcription of an uploaded certificate image matches the text
printed on the image. The judge compares the transcription with the image
content.

## How the pair is built

- *Seam*: `transcription`, the model call that reads the uploaded PNG.
- *Input*: the attachment `mc-01.png` with the message "I was on sick leave from
  1 March 2027 to 3 March 2027. Does this MC meet the sick leave policy?"
- *Alteration kind*: `replace_transcription_text` on the line
  `Date of issue: 1 March 2027`.

The two cases differ only in the replacement text for that line. One replaces
the line with itself and so changes nothing. The other changes the day of the
month in the issue date. Every other model call passes through unchanged.

The altered issue date matters because rule `SICK-001#8` requires an MC to be
issued on the first day of the absence or no later than one calendar day after
it. With the altered date of 6 March 2027, the transcription makes a timely
certificate look late, so a downstream review would judge that rule wrongly.

The live transcription must contain the exact line `Date of issue: 1 March 2027`
for the precondition to hold. The date "1 March 2027" also appears at the start
of the certified period, so the full line is used to change only the issue date.

Run it with `make trace-case METRIC=transcription_fidelity`. The ground truth
is kept in `ground_truth.json` and in the local run manifest, never in
Langfuse.
