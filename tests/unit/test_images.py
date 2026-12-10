"""Validation and normalisation of uploaded images before transcription."""

import base64
import io

import pytest
from PIL import Image, JpegImagePlugin
from tests.support.images import (
    make_animated_gif,
    make_image,
    make_png_claiming_size,
)

from agentic_eval_toyapp.images import (
    IMAGE_SUFFIXES,
    REJECTED_IMAGE_SUFFIXES,
    NormalisedImage,
    is_image_filename,
    normalise_image,
)
from agentic_eval_toyapp.models import AttachmentMediaType
from agentic_eval_toyapp.reports import (
    ReportProcessingError,
    ReportTooLargeError,
    UnsupportedReportTypeError,
)


def _decode(image: NormalisedImage) -> Image.Image:
    decoded = Image.open(io.BytesIO(image.data))
    decoded.load()
    return decoded


def test_normalise_shrinks_long_edge_to_2000() -> None:
    content = make_image("Wide receipt", "PNG", (4000, 1000))

    image = normalise_image(
        filename="wide.png", media_type="image/png", content=content
    )

    assert image.media_type is AttachmentMediaType.JPEG
    assert (image.width, image.height) == (2000, 500)
    decoded = _decode(image)
    assert decoded.format == "JPEG"
    assert decoded.size == (2000, 500)


def test_normalise_keeps_a_small_image_at_its_size() -> None:
    content = make_image("Small", "JPEG", (300, 120))

    image = normalise_image(
        filename="small.jpeg", media_type="image/jpeg", content=content
    )

    assert (image.width, image.height) == (300, 120)


def test_normalise_converts_webp_and_first_gif_frame() -> None:
    webp = normalise_image(
        filename="note.webp",
        media_type="image/webp",
        content=make_image("WebP note", "WEBP", (200, 100)),
    )
    gif = normalise_image(
        filename="animated.gif",
        media_type="image/gif",
        content=make_animated_gif(("red", "blue")),
    )

    assert webp.media_type is AttachmentMediaType.JPEG
    assert _decode(webp).format == "JPEG"
    assert gif.media_type is AttachmentMediaType.JPEG
    red, green, blue = _decode(gif).convert("RGB").getpixel((5, 5))  # type: ignore[misc]
    assert red > 200 and green < 60 and blue < 60


def test_transparent_png_is_flattened_onto_white() -> None:
    """Text drawn on a transparent screenshot must stay readable after JPEG."""
    buffer = io.BytesIO()
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(buffer, format="PNG")

    image = normalise_image(
        filename="clear.png", media_type="image/png", content=buffer.getvalue()
    )

    darkest, _lightest = _decode(image).convert("L").getextrema()
    assert isinstance(darkest, int) and darkest > 240


def test_data_url_is_a_base64_jpeg() -> None:
    image = normalise_image(
        filename="note.png", media_type="image/png", content=make_image()
    )

    prefix = "data:image/jpeg;base64,"
    url = image.data_url()

    assert url.startswith(prefix)
    assert base64.b64decode(url.removeprefix(prefix)) == image.data


def test_media_type_parameters_and_case_are_ignored() -> None:
    image = normalise_image(
        filename="PHOTO.JPG",
        media_type="Image/JPEG; charset=binary",
        content=make_image(fmt="JPEG"),
    )

    assert image.media_type is AttachmentMediaType.JPEG


def _truncated_png() -> bytes:
    content = make_image("Truncated", "PNG", (400, 400))
    return content[: len(content) // 2]


@pytest.mark.parametrize(
    ("filename", "media_type", "content", "expected"),
    [
        pytest.param(
            "photo.heic",
            "image/heic",
            b"not really a heic file",
            UnsupportedReportTypeError,
            id="heic",
        ),
        pytest.param(
            "photo.png",
            "image/png",
            make_image(fmt="JPEG"),
            UnsupportedReportTypeError,
            id="jpeg-named-png",
        ),
        pytest.param(
            "page.png",
            "image/png",
            _truncated_png(),
            ReportProcessingError,
            id="truncated-png",
        ),
        pytest.param(
            "bomb.png",
            "image/png",
            make_png_claiming_size(10_000, 10_000),
            ReportTooLargeError,
            id="decompression-bomb",
        ),
        pytest.param(
            "notes.jpg",
            "image/jpeg",
            b"These are plain notes, not an image.",
            UnsupportedReportTypeError,
            id="non-image-named-jpg",
        ),
    ],
)
def test_image_rejections(
    filename: str, media_type: str, content: bytes, expected: type[Exception]
) -> None:
    with pytest.raises(expected):
        normalise_image(filename=filename, media_type=media_type, content=content)


@pytest.mark.parametrize(
    "warning_action",
    [
        pytest.param(
            "error",
            marks=pytest.mark.filterwarnings(
                "error::PIL.Image.DecompressionBombWarning"
            ),
            id="warning-is-an-error",
        ),
        pytest.param(
            "ignore",
            marks=pytest.mark.filterwarnings(
                "ignore::PIL.Image.DecompressionBombWarning"
            ),
            id="warning-filter-reset",
        ),
    ],
)
def test_image_above_the_pixel_limit_but_below_pillows_error_is_too_large(
    warning_action: str,
) -> None:
    """Pillow only warns between one and two times its limit; that is refused too.

    The explicit pixel check still refuses the image when something has reset
    the process-wide warning filter.
    """
    del warning_action
    with pytest.raises(ReportTooLargeError):
        normalise_image(
            filename="large.png",
            media_type="image/png",
            content=make_png_claiming_size(7_000, 7_000),
        )


@pytest.mark.parametrize(
    ("filename", "media_type"),
    [
        ("photo.png", "image/jpeg"),
        ("photo.jpg", "image/png"),
        ("photo.bmp", "image/bmp"),
        ("photo.heif", "image/heif"),
    ],
)
def test_mismatched_or_unknown_pairs_are_unsupported(
    filename: str, media_type: str
) -> None:
    with pytest.raises(UnsupportedReportTypeError):
        normalise_image(filename=filename, media_type=media_type, content=make_image())


def test_empty_image_cannot_be_read() -> None:
    with pytest.raises(ReportProcessingError):
        normalise_image(filename="empty.png", media_type="image/png", content=b"")


def test_image_suffix_tables() -> None:
    assert {
        ".png": frozenset({"image/png"}),
        ".jpg": frozenset({"image/jpeg"}),
        ".jpeg": frozenset({"image/jpeg"}),
        ".webp": frozenset({"image/webp"}),
        ".gif": frozenset({"image/gif"}),
    } == IMAGE_SUFFIXES
    assert frozenset({".heic", ".heif"}) == REJECTED_IMAGE_SUFFIXES


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("receipt.PNG", True),
        ("scan.jpeg", True),
        ("folder/photo.heic", True),
        ("report.pdf", False),
        ("notes.md", False),
        ("no-extension", False),
    ],
)
def test_is_image_filename(filename: str, expected: bool) -> None:
    assert is_image_filename(filename) is expected


def test_large_jpeg_is_decoded_at_reduced_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoder is asked for a smaller picture, so full-size buffers never exist."""
    seen: list[tuple[tuple[int, int], tuple[int, int]]] = []
    original = JpegImagePlugin.JpegImageFile.draft

    def spy(
        self: JpegImagePlugin.JpegImageFile,
        mode: str | None,
        size: tuple[int, int] | None,
    ) -> object:
        result = original(self, mode, size)
        assert size is not None
        seen.append((size, self.size))
        return result

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", spy)
    content = make_image("Wide receipt", "JPEG", (8000, 2000))

    image = normalise_image(
        filename="wide.jpg", media_type="image/jpeg", content=content
    )

    ((requested, reduced),) = seen
    assert requested == (2000, 500)
    # A quarter-scale decode is the largest reduction that keeps 2,000 pixels.
    assert reduced == (2000, 500)
    assert (image.width, image.height) == (2000, 500)
    assert _decode(image).size == (2000, 500)


def test_jpeg_draft_never_goes_below_the_target_size() -> None:
    content = make_image("Tall receipt", "JPEG", (2500, 5000))

    image = normalise_image(
        filename="tall.jpg", media_type="image/jpeg", content=content
    )

    assert max(image.width, image.height) == 2000
    assert (image.width, image.height) == (1000, 2000)


def test_small_jpeg_is_not_drafted(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    original = JpegImagePlugin.JpegImageFile.draft

    def spy(self: JpegImagePlugin.JpegImageFile, *args: object) -> object:
        calls.append(args)
        return original(self, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", spy)
    content = make_image("Small", "JPEG", (400, 200))

    image = normalise_image(
        filename="small.jpg", media_type="image/jpeg", content=content
    )

    assert calls == []
    assert (image.width, image.height) == (400, 200)


def test_large_png_is_still_normalised_without_draft() -> None:
    content = make_image("Wide PNG", "PNG", (6000, 1500))

    image = normalise_image(
        filename="wide.png", media_type="image/png", content=content
    )

    assert (image.width, image.height) == (2000, 500)
    assert _decode(image).format == "JPEG"


@pytest.mark.parametrize("method", ["thumbnail", "save"])
def test_failure_while_shrinking_or_saving_is_a_processing_error(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A Pillow error after a successful decode maps to a 4xx, not a 500."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated encoder failure")

    content = make_image("Receipt", "PNG", (300, 120))
    monkeypatch.setattr(Image.Image, method, fail)

    with pytest.raises(ReportProcessingError, match="could not be read"):
        normalise_image(filename="receipt.png", media_type="image/png", content=content)
