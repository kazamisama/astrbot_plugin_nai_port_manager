"""Colorize reply, actual Director request shape and two-hop provenance."""

import base64
import hashlib
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

import novelai
import test_m1 as harness
from test_background import cutout, zipped


class ColorizeTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def test_reply_uses_only_line_art_and_both_parents_survive_reload(self):
        size = (1216, 832)
        original = cutout((91, 35, 48), size, False)
        grayscale = Image.new("L", size, 255)
        grayscale.paste(18, (121, 3, 124, 52))
        stream = BytesIO()
        grayscale.save(stream, "PNG")
        sketch = stream.getvalue()
        colored = cutout((71, 162, 139), size, False)
        self.upstream.return_value = original
        b_event = harness.Event(message_id="B")
        base = json.loads(await self.plugin.nai_generate(b_event, "B"))
        posts = []

        async def director(request):
            wire = await request.json()
            posts.append(wire["req_type"])
            self.assertEqual(request.headers["Accept"], "application/zip")
            if wire["req_type"] == "lineart":
                response = sketch
            else:
                self.assertEqual(set(wire), {"req_type", "width", "height", "image", "prompt", "defry"})
                self.assertEqual((wire["req_type"], wire["prompt"], wire["defry"]), ("colorize", "", 0))
                self.assertEqual((wire["width"], wire["height"]), size)
                with Image.open(BytesIO(base64.b64decode(wire["image"], validate=True))) as source:
                    self.assertEqual(source.convert("L").tobytes(), grayscale.tobytes())
                    self.assertEqual(source.getpixel((0, 0)), (255, 255, 255, 255))
                response = colored
            return web.Response(body=zipped([("image_0.png", response)]), content_type="application/zip")

        app = web.Application()
        app.router.add_post("/ai/augment-image", director)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "AUGMENT_URL", str(server.make_url("/ai/augment-image"))))
        line_event = harness.Event(message_id="line")
        line_event.components = [harness.Reply([harness.Plain(b_event.sent[0][1])], sender_id="fixture-bot")]
        line = json.loads(await self.plugin.nai_lineart(line_event))
        event = harness.Event(message_id="color")
        event.components = [harness.Reply([harness.Plain(line_event.sent[0][1])], sender_id="fixture-bot")]
        event.text, event.stop_event = "上色", Mock()
        await self.plugin.colorize_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], colored)

        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        replay = json.loads(await self.plugin.nai_colorize(event))
        self.assertEqual(posts, ["lineart", "colorize"])
        self.web_request.query = {"kind": "colorize"}
        gallery_item, = (await self.route("/gallery/list")())["items"]
        self.assertEqual(gallery_item["asset_id"], replay["asset_id"])
        self.web_request.query = {"asset_id": replay["asset_id"]}
        saved, _ = await self.route("/gallery/download")()
        self.assertEqual(saved.read_bytes(), colored)
        current = replay["run_id"]
        for action, parent, content in (("colorize", line, sketch), ("lineart", base, original)):
            self.web_request.query = {"run_id": current}
            detail = (await self.route("/runs/detail")())["record"]
            self.assertEqual(detail["payload"]["action"], action)
            self.assertEqual(detail["payload"]["image"], parent["asset_id"])
            self.assertEqual(detail["source"]["sha256"], hashlib.sha256(content).hexdigest())
            src, _ = await self.route("/runs/source")()
            self.assertEqual(src.read_bytes(), content)
            current = detail["source"]["parent_run_id"]
            self.assertEqual(current, parent["run_id"])

    async def test_explicit_colors_bad_response_and_access(self):
        file = self.plugin.store.images / "sketch.png"
        file.write_bytes(cutout((100, 100, 100), (832, 1216)))
        event = harness.Event(message_id="bad-color")
        event.components = [harness.ChatImage(file)]
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=b"not a zip")) as post:
            failed = json.loads(await self.plugin.nai_colorize(event, "  coral raincoat  "))
            self.assertEqual(failed["status"], "unknown")
            self.assertIn("上色 PNG", failed["message"])
            self.assertEqual(post.await_args.args[2]["prompt"], "coral raincoat")
            self.assertEqual(self.plugin.store.get(failed["run_id"])["payload"]["prompt"], "coral raincoat")
            self.assertEqual(json.loads(await self.plugin.nai_colorize(event))["run_id"], failed["run_id"])
            key = self.plugin.store.get_source(failed["run_id"])["asset_id"]
            foreign = harness.Event(origin="other-room", message_id="foreign")
            foreign.text = "/nai_colorize " + key
            reply, = [r async for r in self.plugin.colorize_command(foreign, key)]
            self.assertIn("当前会话", reply)
            post.assert_awaited_once()

