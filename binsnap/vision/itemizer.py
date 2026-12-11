"""Optional: ask Claude what is in the photo.

The mass estimate never depends on this. With ``ANTHROPIC_API_KEY`` set, a snap
also gets (a) the name of the food, matched to one of the kitchen's own items so
staff don't have to pick it from the list, (b) a likely reason it is being thrown
away, and (c) Claude's own independent gram estimate, shown next to the on-device
one. Without a key the app simply asks staff to pick the item.

Model: ``BINSNAP_MODEL`` (default ``claude-opus-5-5``).
"""
from __future__ import annotations

import base64
import io
import os
from typing import Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

DEFAULT_MODEL = "claude-opus-5-5"
MAX_SIDE = 1024  # px; enough to recognise food, keeps image tokens (and cost) low

SYSTEM = """You help a small commercial kitchen log food it is about to throw away.
You are shown one photo taken from above of the food (on a tray, plate, pan or in a bin).

Report what you can actually see. Kitchen staff will correct you, and a wrong confident
answer costs them more time than an honest "unsure", so set `confident` to false whenever
the food is hard to identify or the photo is unclear. If the photo shows no food, say so
in `description`, set `confident` to false and `grams` to 0.

For `grams`, estimate the edible mass in the photo. Typical reference points: a dinner
plate is about 27 cm across, a cafeteria tray about 35 x 45 cm, a croissant about 70 g,
a cup of cooked rice about 160 g."""


class PhotoReading(BaseModel):
    description: str = Field(description="One short sentence: what food is visible.")
    item_name: Optional[str] = Field(
        description="Exactly one name from the kitchen's item list if the main food matches it, otherwise null.")
    reason: Literal["overproduction", "spoilage", "plate_waste", "damaged", "unknown"] = Field(
        description="Why it is most likely being discarded, judged only from what is visible.")
    grams: float = Field(description="Estimated edible mass in grams.")
    confident: bool


def enabled() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def model_name() -> str:
    return os.environ.get("BINSNAP_MODEL", DEFAULT_MODEL)


def _jpeg_b64(img: Image.Image) -> str:
    img = img.copy()
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def read_photo(img: Image.Image, item_names: list[str], client=None, model: str | None = None) -> dict:
    """Return ``{"reading": PhotoReading | None, "usage": {...}, "model": str, "error": str | None}``."""
    import anthropic

    client = client or anthropic.Anthropic()
    model = model or model_name()
    items = "\n".join(f"- {n}" for n in item_names) or "(the kitchen has not listed any items yet)"
    try:
        resp = client.beta.messages.parse(
            model=model,
            max_tokens=2000,
            system=SYSTEM,
            output_config={"effort": "low"},
            output_format=PhotoReading,
            # if a safety classifier declines, let the API retry on its default fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(img)}},
                {"type": "text", "text": f"The kitchen's item list:\n{items}"},
            ]}],
        )
    except anthropic.RateLimitError as exc:
        return {"reading": None, "usage": {}, "model": model, "error": f"rate limited: {exc}"}
    except anthropic.APIStatusError as exc:
        return {"reading": None, "usage": {}, "model": model, "error": f"API error {exc.status_code}"}
    except anthropic.APIConnectionError:
        return {"reading": None, "usage": {}, "model": model, "error": "could not reach the Claude API"}
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return {"reading": None, "usage": usage, "model": resp.model, "error": f"no reading ({resp.stop_reason})"}
    reading = resp.parsed_output
    if reading.item_name not in item_names:
        reading.item_name = None
    return {"reading": reading, "usage": usage, "model": resp.model, "error": None}
