"""Cache of downloaded images, kept separately from messages."""

import asyncio
from base64 import b64encode
from collections import OrderedDict
import io
import logging
from typing import Any, Optional

import discord
import httpx
from PIL import Image as PILImage, ImageOps

Image = dict[str, Any] # An "image_url" content part for the LLM

MAX_SIDE = 2048 # Long side of resized images, in pixels
MIN_SIDE = 256 # Stop shrinking below this


class MediaCache:
    """The most recently used images, by attachment ID (links expire, IDs don't). Images over max_image_bytes are resized."""

    def __init__(self, client: httpx.AsyncClient, max_images: int = 50, max_image_bytes: int = 1024 * 1024) -> None:
        self.client = client
        self.max_images = max_images
        self.max_image_bytes = max_image_bytes
        self._images: OrderedDict[int, Image] = OrderedDict() # Least recently used first
        self._downloads: dict[int, asyncio.Task] = {} # So an image needed twice at once is downloaded once

    async def get(self, att: discord.Attachment) -> Optional[Image]:
        """The image, downloaded if it isn't cached. None if it can't be downloaded."""
        if (image := self._images.get(att.id)) is not None:
            self._images.move_to_end(att.id)
            return image
        if att.id not in self._downloads:
            self._downloads[att.id] = asyncio.create_task(self._download(att))
        return await self._downloads[att.id]

    async def _download(self, att: discord.Attachment) -> Optional[Image]:
        try:
            resp = await self.client.get(att.url)
            resp.raise_for_status()
            data, content_type = resp.content, att.content_type
            if len(data) > self.max_image_bytes:
                original_size = len(data)
                data = await asyncio.to_thread(shrink_image, data, self.max_image_bytes) # Resizing would block the bot
                content_type = "image/jpeg"
                logging.info(f"Resized image {att.filename} from {original_size / 1024:.0f} KB to {len(data) / 1024:.0f} KB")
        except Exception as e:
            logging.warning(f"Could not download image {att.filename}: {e!r}")
            return None
        finally:
            del self._downloads[att.id]

        image = dict(type="image_url", image_url=dict(url=f"data:{content_type};base64,{b64encode(data).decode()}"))
        self._images[att.id] = image
        while len(self._images) > self.max_images:
            self._images.popitem(last=False)
        return image


def shrink_image(data: bytes, max_bytes: int) -> bytes:
    """Re-encode an image as a JPEG of at most max_bytes, making it smaller until it fits."""
    with PILImage.open(io.BytesIO(data)) as original:
        img = ImageOps.exif_transpose(original) # Phone photos are often rotated only in their metadata

        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha: # JPEG has no transparency, so put it on white
            rgba = img.convert("RGBA")
            img = PILImage.new("RGB", rgba.size, "white")
            img.paste(rgba, mask=rgba.getchannel("A"))
        else:
            img = img.convert("RGB")

        img.thumbnail((MAX_SIDE, MAX_SIDE))
        quality = 85
        while True:
            buffer = io.BytesIO()
            img.save(buffer, "JPEG", quality=quality, optimize=True)
            if buffer.tell() <= max_bytes:
                return buffer.getvalue()
            if quality > 70:
                quality -= 10
            elif max(img.size) * 0.75 >= MIN_SIDE:
                img = img.resize((round(img.width * 0.75), round(img.height * 0.75)), PILImage.LANCZOS)
            else:
                raise ValueError(f"could not make it smaller than {max_bytes} bytes")
