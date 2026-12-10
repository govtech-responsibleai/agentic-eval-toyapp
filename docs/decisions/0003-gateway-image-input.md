# 0003: Transcribe images through the gateway with structured output

Status: accepted. Part of the HR assistant redesign (issue #114), Stage 1.

## Context

The redesign transcribes each uploaded image once, with one model call that
returns strict JSON-schema output (`{"legible": boolean, "text": string}`).
Before that step was built, nobody had confirmed two things about the
OpenAI-compatible gateway:

- *Image input*: whether it passes `image_url` content parts through to the
  model.
- *Images with structured output*: whether it accepts `response_format` with a
  strict `json_schema` in the same request as an image.

`scripts/check_gateway_images.py` separates the two questions. It draws a
synthetic image with Pillow and sends it three ways:

- *Check A*: a PNG with plain text output and no `response_format`.
- *Check B*: a PNG with strict structured output, which is the combination the
  design needs.
- *Check C*: the same as B, sent as a JPEG.

Each check passes only when the reply contains both markers drawn in the image,
`QX-4821` and `14 March 2026`.

## Result

The check was run on 9 December 2026 against the default model, `gpt-5.6-luna`,
through the gateway at `api.ai.tech.gov.sg`.

| Check | Request | Result |
|---|---|---|
| A | PNG, plain text output | Pass |
| B | PNG, strict structured output | Pass |
| C | JPEG, strict structured output | Pass |

The script exited with code 0. The opt-in live test,
`tests/integration/test_gateway_images_live.py`, passed in the same session.

## Decision

Build the transcription step as the plan describes. It uses one call with an
`image_url` part and the strict `{legible, text}` schema. The plain-text
fallback, in which a reply of `ILLEGIBLE` means the image can't be read, is not
needed.

Every image is re-encoded as JPEG before it is transcribed, so check C is the
case the app will rely on.

## Consequences

- *No separate model route*: images go through the same gateway, model and
  rate-limited client as every other model call.
- *Rechecking*: this result holds for the model and gateway tested on the date
  above. If either changes, rerun `uv run python scripts/check_gateway_images.py`
  before relying on image uploads. The script exits non-zero when check B fails.
- *What the check doesn't cover*: it proves that the gateway passes images
  through and that the model reads clean printed text. It says nothing about
  photos of real paper, handwriting or low-quality scans. Those are covered by
  the transcription scenario pair and by manual testing with phone photos.
