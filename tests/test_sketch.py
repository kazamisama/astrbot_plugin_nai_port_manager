"""Sketch request, chat delivery and Dashboard provenance."""

import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import novelai
import test_m1 as harness
from test_background import cutout, zipped


class SketchTests(harness.PluginFixture):
    async def test_sketch_reply_uses_original_and_replay_does_not_submit(self):
        original = cutout((27, 42, 68), (1216, 832), False)
        sketch = cutout((226, 221, 215), (1216, 832), False)
        self.upstream.return_value = original
        initial = harness.Event(message_id="original")
        parent = json.loads(await self.plugin.nai_generate(initial, "person holding an umbrella"))
        event = harness.Event(message_id="sketch")
        event.text, event.stop_event = "转成草稿", Mock()
        event.components = [harness.Reply([harness.Plain(initial.sent[0][1])], sender_id="fixture-bot")]
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=zipped([("image_0.png", sketch)]))) as post:
            await self.plugin.sketch_reply(event)
            event.stop_event.assert_called_once()
            self.assertEqual(event.sent[0][0], sketch)
            await self.plugin.terminate()
            self.plugin = await self.load_instance()
            replay = json.loads(await self.plugin.nai_sketch(event))
        post.assert_awaited_once()
        endpoint, _, wire, accept = post.await_args.args
        self.assertEqual((endpoint, accept), (novelai.AUGMENT_URL, "application/zip"))
        with Image.open(BytesIO(base64.b64decode(wire["image"], validate=True))) as sent:
            self.assertEqual(sent.size, (1216, 832))
            with Image.open(BytesIO(original)) as expected:
                self.assertEqual(sent.convert("RGBA").tobytes(), expected.convert("RGBA").tobytes())
        self.assertEqual({k: v for k, v in wire.items() if k != "image"},
                         {"req_type": "sketch", "width": 1216, "height": 832})
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"kind": "sketch"}
        item, = (await routes["gallery/list"]())["items"]
        self.assertEqual(item["asset_id"], replay["asset_id"])
        self.web_request.query = {"run_id": replay["run_id"]}
        detail = (await routes["runs/detail"]())["record"]
        self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
        self.assertEqual(detail["payload"]["image"], parent["asset_id"])
        download, _ = await routes["runs/source"]()
        self.assertEqual(download.read_bytes(), original)

    async def test_missing_source_and_bad_archive(self):
        event = harness.Event(message_id="sketch-missing")
        event.text, event.send, event.stop_event = "转成草稿", AsyncMock(), Mock()
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=b"bad ZIP")) as post:
            await self.plugin.sketch_reply(event)
            event.stop_event.assert_called_once()
            self.assertIn("请回复一张图", event.send.await_args.args[0])
            self.assertEqual(self.plugin.store.list_recent(), [])
            post.assert_not_awaited()
            file = self.plugin.store.images.parent / "input.png"
            file.write_bytes(cutout((45, 56, 67), (832, 1216)))
            attached = harness.Event(message_id="sketch-attached")
            attached.components = [harness.ChatImage(file)]
            failed = json.loads(await self.plugin.nai_sketch(attached))
            self.assertEqual(failed["status"], "unknown")
            self.assertIn("草稿 PNG", failed["message"])
            ref = self.plugin.store.get_source(failed["run_id"])["asset_id"]
            foreign = harness.Event(origin="elsewhere", message_id="foreign")
            foreign.text = "/nai_sketch " + ref
            note, = [r async for r in self.plugin.sketch_command(foreign, ref)]
            self.assertIn("当前会话", note)
            post.assert_awaited_once()
