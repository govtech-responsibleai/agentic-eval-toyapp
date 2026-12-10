"""Validate uploaded images and normalise them to bounded JPEGs.

Every accepted image is shrunk so its longest edge is at most 2,000 pixels and
re-encoded as JPEG at quality 85. The transcriber and the stores therefore only
ever see one well-formed format, whatever the upload looked like.
"""

import base64
import io
import warnings
from dataclasses import dataclass, field
from pathlib import PurePath

from PIL import (
    GifImagePlugin,
    Image,
    ImageOps,
    JpegImagePlugin,
    PngImagePlugin,
    UnidentifiedImageError,
    WebPImagePlugin,
)

from agentic_eval_toyapp.models import AttachmentMediaType
from agentic_eval_toyapp.reports import (
    ReportProcessingError,
    ReportTooLargeError,
    UnsupportedReportTypeError,
)

# A phone photo is about 12 to 50 megapixels. Pillow warns above this limit and
# refuses above twice it, so the warning is made an error below to refuse
# anything larger than the limit itself.
MAX_IMAGE_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
# Set once at import so no request has to change the process-wide warning
# filters while another thread may be reading them.
warnings.filterwarnings("error", category=Image.DecompressionBombWarning)

# Importing the decoders registers them with Pillow. Pillow only registers a
# few formats on its own, and `Image.open(formats=...)` fails with a KeyError
# for any format that is not registered yet.
_DECODERS = (
    GifImagePlugin,
    JpegImagePlugin,
    PngImagePlugin,
    WebPImagePlugin,
)

JPEG_QUALITY = 85

IMAGE_SUFFIXES: dict[str, frozenset[str]] = {
    ".png": frozenset({AttachmentMediaType.PNG.value}),
    ".jpg": frozenset({AttachmentMediaType.JPEG.value}),
    ".jpeg": frozenset({AttachmentMediaType.JPEG.value}),
    ".webp": frozenset({AttachmentMediaType.WEBP.value}),
    ".gif": frozenset({AttachmentMediaType.GIF.value}),
}

# HEIC needs a native decoder that this app does not ship. iOS Safari already
# converts photos to JPEG when a web page picks a file, so these are refused
# with a message that asks for a JPEG or PNG instead.
REJECTED_IMAGE_SUFFIXES = frozenset({".heic", ".heif"})

# The Pillow decoders allowed for each suffix. The JPEG decoder also opens the
# MPO files that some phone cameras write, which are JPEGs with extra previews.
_PILLOW_FORMATS: dict[str, tuple[str, ...]] = {
    ".png": ("PNG",),
    ".jpg": ("JPEG",),
    ".jpeg": ("JPEG",),
    ".webp": ("WEBP",),
    ".gif": ("GIF",),
}


class UnsupportedImageFormatError(UnsupportedReportTypeError):
    """Raised for HEIC and HEIF uploads, which need a JPEG or PNG instead."""


@dataclass(frozen=True, slots=True)
class NormalisedImage:
    """A re-encoded JPEG that is ready to transcribe and store."""

    data: bytes = field(repr=False)
    media_type: AttachmentMediaType
    width: int
    height: int

    def data_url(self) -> str:
        """Return the image as a base64 data URL for an `image_url` content part."""
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.media_type.value};base64,{encoded}"


def _suffix(filename: str) -> str:
    return PurePath(filename.replace("\\", "/")).suffix.lower()


def is_image_filename(filename: str) -> bool:
    """Return whether the upload route should treat this file as an image.

    HEIC and HEIF names count as images, so they reach the image path and get
    its specific refusal rather than the generic unsupported-type error.
    """
    suffix = _suffix(filename)
    return suffix in IMAGE_SUFFIXES or suffix in REJECTED_IMAGE_SUFFIXES


def normalise_image(
    *,
    filename: str,
    media_type: str,
    content: bytes,
    max_edge: int = 2000,
) -> NormalisedImage:
    """Validate one uploaded image and return it as a bounded JPEG.

    Call this from a worker thread: decoding and resizing a large photo takes
    long enough to stall the event loop.
    """
    suffix = _suffix(filename)
    if suffix in REJECTED_IMAGE_SUFFIXES:
        raise UnsupportedImageFormatError("HEIC and HEIF images are not supported")
    normalised_media_type = media_type.partition(";")[0].strip().lower()
    accepted_media_types = IMAGE_SUFFIXES.get(suffix)
    if accepted_media_types is None or normalised_media_type not in (
        accepted_media_types
    ):
        raise UnsupportedReportTypeError(
            "filename extension and media type are not a supported image pair"
        )
    if not content:
        raise ReportProcessingError("image is empty")
    allowed_formats = _PILLOW_FORMATS[suffix]
    try:
        _verify(content, allowed_formats)
        # Pillow cannot decode an image after `verify()`, so decoding starts
        # again from a fresh handle on the same bytes.
        with Image.open(io.BytesIO(content), formats=allowed_formats) as image:
            image.seek(0)  # An animated GIF contributes only its first frame.
            _request_reduced_jpeg_decode(image, max_edge)
            image.load()
            rgb = _flatten_to_rgb(ImageOps.exif_transpose(image))
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    except (UnsupportedReportTypeError, ReportTooLargeError):
        raise
    except UnidentifiedImageError as error:
        raise UnsupportedReportTypeError(
            "file content is not an image of the declared type"
        ) from error
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ReportTooLargeError("image exceeds the pixel limit") from error
    except Exception as error:
        raise ReportProcessingError("image could not be read") from error
    return NormalisedImage(
        data=buffer.getvalue(),
        media_type=AttachmentMediaType.JPEG,
        width=rgb.width,
        height=rgb.height,
    )


def _request_reduced_jpeg_decode(image: Image.Image, max_edge: int) -> None:
    """Ask the JPEG decoder for a smaller picture before any pixels are decoded.

    A 40-megapixel photo needs hundreds of megabytes at full size, and the
    result is shrunk to `max_edge` anyway. The decoder can scale by a half, a
    quarter or an eighth while it reads, and it never goes below the requested
    size, so the thumbnail step afterwards still has enough pixels to work
    from. The request keeps the image's aspect ratio, because asking for a
    square would stop a long, narrow photo from being reduced at all.
    """
    if image.format != "JPEG":
        return
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return
    scale = max_edge / longest
    image.draft("RGB", (max(1, round(width * scale)), max(1, round(height * scale))))


def _verify(content: bytes, allowed_formats: tuple[str, ...]) -> None:
    """Check the header, the pixel count and the file structure without decoding."""
    with Image.open(io.BytesIO(content), formats=allowed_formats) as probe:
        # The warning filter above can be undone by code that resets warning
        # filters, such as a test runner, so the limit is also checked here.
        width, height = probe.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ReportTooLargeError("image exceeds the pixel limit")
        probe.verify()


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Put any transparency on white, so dark text on a clear background stays visible."""
    has_alpha = image.mode in {"RGBA", "LA", "PA"} or (
        image.mode == "P" and "transparency" in image.info
    )
    if not has_alpha:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGB", rgba.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background
