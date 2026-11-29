"""Declutter receives the replied sketch and keeps both source links."""

import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import novelai
import test_m1 as harness
from test_background import cutout, zipped


class DeclutterTests(harness.PluginFixture):
    async def test_reply_cleaning_preserves_sketch_and_base_after_reload(self):
        size = (1216, 832)
        base, sketch, cleaned = [cutout(rgb, size, False) for rgb in ((23, 58, 72), (91, 92, 93), (212, 213, 214))]
        self.upstream.return_value = base
        original = harness.Event(message_id="B")
        base_row = json.loads(await self.plugin.nai_generate(original, "umbrella"))
        post = AsyncMock(side_effect=[zipped([("image_0.png", png)]) for png in (sketch, cleaned)])
        with patch.object(novelai, "_post_bytes", post):
            drawing = harness.Event(message_id="sketch")
            drawing.text = "/nai_sketch " + base_row["asset_id"]
            sketch_row = json.loads(await self.plugin.nai_sketch(drawing))
            reply = harness.Event(message_id="declutter")
            reply.text, reply.stop_event = "清理杂物", Mock()
            reply.components = [harness.Reply([harness.Plain(drawing.sent[0][1])], sender_id="fixture-bot")]
            await self.plugin.declutter_reply(reply)
            self.assertEqual(reply.sent[0][0], cleaned)
            reply.stop_event.assert_called_once()
            await self.plugin.terminate()
            self.plugin = await self.load_instance()
            reply.send = AsyncMock()
            await self.plugin.declutter_reply(reply)
            replay = json.loads(await self.plugin.nai_declutter(reply))
            self.assertIn(replay["run_id"], reply.send.await_args.args[0])
        self.assertEqual([call.args[2]["req_type"] for call in post.await_args_list], ["sketch", "declutter"])
        url, _, wire, accept = post.await_args.args
        self.assertEqual((url, accept), (novelai.AUGMENT_URL, "application/zip"))
        self.assertEqual(set(wire), {"req_type", "image", "width", "height"})
        self.assertEqual((wire["width"], wire["height"]), size)
        with Image.open(BytesIO(base64.b64decode(wire["image"]))) as sent, Image.open(BytesIO(sketch)) as expected:
            self.assertEqual(sent.convert("RGBA").tobytes(), expected.convert("RGBA").tobytes())
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"kind": "declutter"}
        item, = (await routes["gallery/list"]())["items"]
        self.assertEqual(item["asset_id"], replay["asset_id"])
        current = replay["run_id"]
        for action, parent, image in (("declutter", sketch_row, sketch), ("sketch", base_row, base)):
            self.web_request.query = {"run_id": current}
            detail = (await routes["runs/detail"]())["record"]
            self.assertEqual(detail["payload"]["action"], action)
            self.assertEqual(detail["payload"]["image"], parent["asset_id"])
            self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
            download, _ = await routes["runs/source"]()
            self.assertEqual(download.read_bytes(), image)
            current = detail["source"]["parent_run_id"]

    async def test_missing_source_and_upstream_failure(self):
        event = harness.Event(message_id="missing")
        event.text, event.send, event.stop_event = "清理杂物", AsyncMock(), Mock()
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=b"broken ZIP")) as post:
            await self.plugin.declutter_reply(event)
            self.assertIn("请回复一张图", event.send.await_args.args[0])
            self.assertEqual(self.plugin.store.list_recent(), [])
            post.assert_not_awaited()
            path = self.plugin.store.images.parent / "upload.png"
            path.write_bytes(cutout((77, 78, 79), (832, 1216)))
            command = harness.Event(message_id="bad-response")
            command.components = [harness.ChatImage(path)]
            note, = [m async for m in self.plugin.declutter_command(command, "")]
            self.assertIn("清理杂物 PNG", note)
            again = json.loads(await self.plugin.nai_declutter(command))
            self.assertEqual(again["status"], "unknown")
            post.assert_awaited_once()
