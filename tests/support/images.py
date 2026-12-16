"""Build test images with Pillow at test time, so no binary fixtures are committed."""

import io
import struct
import zlib
from typing import Literal

from PIL import Image, ImageDraw

ImageFormat = Literal["PNG", "JPEG", "WEBP", "GIF"]


def make_image(
    text: str = "Northstar test image",
    fmt: ImageFormat = "PNG",
    size: tuple[int, int] = (400, 200),
) -> bytes:
    """Draw one line of black text on a white image and encode it as `fmt`."""
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).text((10, 10), text, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def make_animated_gif(
    colours: tuple[str, ...] = ("red", "blue"),
    size: tuple[int, int] = (40, 20),
) -> bytes:
    """Encode one solid-colour frame per entry, so tests can tell frames apart."""
    frames = [Image.new("RGB", size, colour) for colour in colours]
    buffer = io.BytesIO()
    frames[0].save(
        buffer, format="GIF", save_all=True, append_images=frames[1:], duration=100
    )
    return buffer.getvalue()


def make_png_claiming_size(width: int, height: int) -> bytes:
    """Return a tiny PNG whose header claims the given dimensions.

    Pillow reads the size from the header before decoding any pixels, so this
    stands in for a decompression bomb without allocating its memory.
    """
    small = io.BytesIO()
    Image.new("L", (1, 1), 255).save(small, format="PNG")
    data = small.getvalue()
    # The IHDR chunk always follows the 8-byte signature: a 4-byte length, the
    # 4-byte type, 13 bytes of fields, then a CRC over the type and fields.
    fields_start = 8 + 8
    fields = bytearray(data[fields_start : fields_start + 13])
    fields[0:8] = struct.pack(">II", width, height)
    crc = struct.pack(">I", zlib.crc32(b"IHDR" + bytes(fields)) & 0xFFFFFFFF)
    return data[:fields_start] + bytes(fields) + crc + data[fields_start + 17 :]
