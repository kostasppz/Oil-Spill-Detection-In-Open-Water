"""Verify that Streamlit actually sends browser-readable image responses."""

import asyncio
from io import BytesIO

from PIL import Image
import pytest
from starlette.responses import Response
from streamlit.web.server.starlette.starlette_gzip_middleware import SelectiveGZipMiddleware


@pytest.mark.parametrize("encoding", [b"gzip", b"identity"])
def test_streamlit_media_sends_png_headers_and_body(encoding):
    buffer = BytesIO()
    Image.new("RGB", (4, 3), "navy").save(buffer, format="PNG")
    endpoint = Response(buffer.getvalue(), media_type="image/png")
    serve = SelectiveGZipMiddleware(endpoint)
    messages = []

    async def record(message):
        messages.append(message)

    async def receive():
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "path": "/media/region-of-interest.png",
        "headers": [(b"accept-encoding", encoding)],
    }
    asyncio.run(serve(scope, receive, record))
    start, body = messages
    assert start["type"] == "http.response.start"
    assert start["status"] == 200
    assert dict(start["headers"])[b"content-type"] == b"image/png"
    assert body["type"] == "http.response.body"
    with Image.open(BytesIO(body["body"])) as image:
        image.load()
        assert image.size == (4, 3)
