"""Fictional evaluation assets, generated entirely in memory."""

import io
from pathlib import Path

from PIL import Image, ImageDraw


def card(color, shape):
    image = Image.new("RGB", (384, 384), "white")
    draw = ImageDraw.Draw(image)
    getattr(draw, shape)((62, 62, 322, 322), fill=color)
    return image


def media():
    import av

    still = io.BytesIO()
    card("green", "ellipse").save(still, "PNG")
    clip = io.BytesIO()
    with av.open(clip, "w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=2)
        stream.width = stream.height = 384
        stream.pix_fmt = "yuv420p"
        for color, shape in [("red", "rectangle"), ("blue", "ellipse")]:
            frame = av.VideoFrame.from_image(card(color, shape))
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return {"card.png": still.getvalue(), "clip.mp4": clip.getvalue()}


def assets():
    return {
        **{
            name: Path(__file__).with_name(name).read_bytes()
            for name in ("sample_api.pdf", "sample_operations.pdf")
        },
        **media(),
    }
