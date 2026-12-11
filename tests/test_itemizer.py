"""The optional Claude reader, with a stand-in client (no network, no key)."""
from types import SimpleNamespace

from PIL import Image

from binsnap.vision import itemizer


class FakeClient:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.kwargs = None
        resp = SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, model="claude-opus-5-5",
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=120))
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse(resp)))

    def _parse(self, resp):
        def parse(**kwargs):
            self.kwargs = kwargs
            return resp
        return parse


IMG = Image.new("RGB", (2000, 1500), (120, 90, 60))


def reading(**kw):
    base = dict(description="Roast chicken pieces.", item_name="Hot protein", reason="overproduction", grams=310.0, confident=True)
    return itemizer.PhotoReading(**{**base, **kw})


def test_reads_photo_and_keeps_known_item():
    fake = FakeClient(reading())
    out = itemizer.read_photo(IMG, ["Hot protein", "Cut fruit"], client=fake)
    assert out["error"] is None and out["reading"].item_name == "Hot protein"
    assert out["usage"] == {"input_tokens": 1500, "output_tokens": 120}
    sent = fake.kwargs
    assert sent["model"] == itemizer.DEFAULT_MODEL and sent["output_format"] is itemizer.PhotoReading
    image = sent["messages"][0]["content"][0]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert "- Cut fruit" in sent["messages"][0]["content"][1]["text"]


def test_item_not_on_the_kitchen_list_is_dropped():
    out = itemizer.read_photo(IMG, ["Cut fruit"], client=FakeClient(reading(item_name="Lobster")))
    assert out["reading"].item_name is None


def test_refusal_is_reported_not_raised():
    out = itemizer.read_photo(IMG, [], client=FakeClient(None, stop_reason="refusal"))
    assert out["reading"] is None and "refusal" in out["error"]


def test_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert not itemizer.enabled()
