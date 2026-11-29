"""Director Tools Line Art through chat, storage and Dashboard, using a local HTTP server."""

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


class LineArtTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def test_reply_posts_once_and_dashboard_links_original(self):
        original = cutout((80, 60, 40), (480, 320), False)
        self.upstream.return_value = original
        initial = harness.Event(message_id="original")
        parent = json.loads(await self.plugin.nai_generate(initial, "rainy tram stop"))
        calls, expected = [], []

        async def augment(request):
            self.assertEqual(request.headers["Accept"], "application/zip")
            wire = await request.json()
            calls.append(wire)
            self.assertEqual(set(wire), {"req_type", "image", "width", "height"})
            self.assertEqual(wire["req_type"], "lineart")
            with Image.open(BytesIO(base64.b64decode(wire["image"], validate=True))) as submitted:
                self.assertEqual(submitted.size, (wire["width"], wire["height"]))
                self.assertAlmostEqual(submitted.width / submitted.height, 1.5, places=2)
                self.assertTrue(1_011_712 <= submitted.width * submitted.height <= 1_048_576)
                self.assertEqual(submitted.getpixel((0, 0)), (80, 60, 40, 255))
                canvas = Image.new("L", submitted.size, 255)
            canvas.paste(30, (12, 12, 18, 150))
            out = BytesIO()
            canvas.save(out, "PNG")
            expected.append(out.getvalue())
            return web.Response(body=zipped([("image_0.png", expected[-1])]), content_type="application/zip")

        app = web.Application()
        app.router.add_post("/ai/augment-image", augment)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "AUGMENT_URL", str(server.make_url("/ai/augment-image"))))

        event = harness.Event(message_id="line-art")
        event.components = [harness.Reply([harness.Plain(initial.sent[0][1])], sender_id="fixture-bot")]
        event.text, event.stop_event = "提取线稿", Mock()
        await self.plugin.line_art_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], expected[0])

        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        replay = json.loads(await self.plugin.nai_lineart(event))
        self.assertEqual(replay["status"], "succeeded")
        self.assertEqual(len(calls), 1)
        self.web_request.query = {"run_id": replay["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
        self.assertEqual(detail["payload"]["image"], parent["asset_id"])
        self.assertEqual(detail["payload"]["action"], "lineart")
        self.assertEqual(detail["sha256"], hashlib.sha256(expected[0]).hexdigest())
        source, _ = await self.route("/runs/source")()
        self.assertEqual(source.read_bytes(), original)
        self.web_request.query = {"kind": "lineart"}
        item, = (await self.route("/gallery/list")())["items"]
        self.assertEqual(item["asset_id"], replay["asset_id"])
        self.web_request.query = {"asset_id": item["asset_id"]}
        line_file, _ = await self.route("/gallery/download")()
        self.assertEqual(line_file.read_bytes(), expected[0])

    async def test_unusable_response_archived_without_retry_or_cross_chat_access(self):
        source = self.plugin.store.images.parent / "source.png"
        source.write_bytes(cutout((32, 20, 10), (832, 1216), False))
        event = harness.Event(message_id="bad-zip")
        event.components = [harness.ChatImage(source)]
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=b"bad zip")) as post:
            result = json.loads(await self.plugin.nai_lineart(event))
            self.assertEqual(result["status"], "unknown")
            self.assertIsNone(self.plugin.store.get(result["run_id"])["asset_id"])
            again = json.loads(await self.plugin.nai_lineart(event))
            self.assertEqual(again["run_id"], result["run_id"])
            ref = self.plugin.store.get_source(result["run_id"])["asset_id"]
            other = harness.Event(origin="other-room", message_id="foreign")
            other.text = "/nai_lineart " + ref
            note, = [m async for m in self.plugin.line_art_command(other, ref)]
            self.assertIn("当前会话", note)
            stranger = harness.Event(sender="other")
            stranger.components = [harness.Reply([harness.ChatImage(source)])]
            stranger.stop_event = Mock()
            await self.plugin.line_art_reply(stranger)
            stranger.stop_event.assert_not_called()
            post.assert_awaited_once()

    def test_rejects_incomplete_or_ambiguous_png_archive(self):
        for entries in ([], [("image_0.png", harness.PNG[:-8])],
                        [("image_0.png", harness.PNG), ("image_1.png", harness.PNG)]):
            with self.subTest(names=[name for name, _ in entries]), self.assertRaises(novelai.GenerationError) as err:
                novelai._decode_director_png(zipped(entries), "线稿")
            self.assertTrue(err.exception.uncertain)

