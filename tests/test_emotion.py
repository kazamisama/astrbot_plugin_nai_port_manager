"""Exercise the Emotion reply, official prompt encoding and scoped source links."""

import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import novelai
import test_m1 as harness
from test_background import cutout, zipped


class EmotionTests(harness.PluginFixture):
    async def test_reply_changes_expression_and_archives_original(self):
        size = (1216, 832)
        original = cutout((20, 50, 90), size, False)
        changed = cutout((90, 50, 20), size, False)
        self.upstream.return_value = original
        first = harness.Event(message_id="original")
        parent = json.loads(await self.plugin.nai_generate(first, "portrait"))
        event = harness.Event(message_id="surprise")
        event.text = "把表情改成惊讶！"
        event.stop_event = Mock()
        event.components = [harness.Reply([harness.Plain(first.sent[0][1])], sender_id="fixture-bot")]
        post = AsyncMock(return_value=zipped([("image_0.png", changed)]))
        with patch.object(novelai, "_post_bytes", post):
            await self.plugin.emotion_reply(event)
            event.stop_event.assert_called_once()
            self.assertEqual(event.sent[0][0], changed)
            await self.plugin.terminate()
            self.plugin = await self.load_instance()
            replay = json.loads(await self.plugin.nai_emotion(event, "surprised"))
        post.assert_awaited_once()
        url, _, body, accept = post.await_args.args
        self.assertEqual((url, accept), (novelai.AUGMENT_URL, "application/zip"))
        pixels = base64.b64decode(body["image"], validate=True)
        with Image.open(BytesIO(pixels)) as sent, Image.open(BytesIO(original)) as expected:
            self.assertEqual(sent.convert("RGBA").tobytes(), expected.convert("RGBA").tobytes())
        self.assertEqual({k: v for k, v in body.items() if k != "image"},
                         dict(req_type="emotion", width=size[0], height=size[1], prompt="surprised;;", defry=0))
        routes = {"/".join(path.split("/")[-2:]): handler
                  for path, handler, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"kind": "emotion"}
        item, = (await routes["gallery/list"]())["items"]
        self.assertEqual(item["asset_id"], replay["asset_id"])
        self.web_request.query = {"run_id": replay["run_id"]}
        detail = (await routes["runs/detail"]())["record"]
        self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
        self.assertEqual(detail["payload"]["image"], parent["asset_id"])
        saved, _ = await routes["runs/source"]()
        self.assertEqual(saved.read_bytes(), original)

    async def test_tool_strength_guidance_and_invalid_inputs(self):
        original = self.plugin.store.images / "upload.png"
        original.write_bytes(cutout((4, 5, 6), (832, 1216)))
        event = harness.Event()
        event.components = [harness.ChatImage(original)]
        with patch.object(novelai, "_post_bytes", new=AsyncMock(return_value=b"bad zip")) as post:
            for name, strength in (("custom", 0), ("惊讶", 6), ("surprised", True)):
                invalid = json.loads(await self.plugin.nai_emotion(event, name, strength))
                self.assertNotIn("run_id", invalid)
            denied = json.loads(await self.plugin.nai_emotion(harness.Event(sender="other"), "开心"))
            self.assertIn("权限", denied["message"])
            self.assertEqual(self.plugin.store.list_recent(), [])
            post.assert_not_awaited()
            failed = json.loads(await self.plugin.nai_emotion(event, " Happy ", 3, "  closed mouth  "))
            self.assertEqual(failed["status"], "unknown")
            self.assertIn("表情 PNG", failed["message"])
            body = post.await_args.args[2]
            self.assertEqual((body["prompt"], body["defry"]), ("happy;;closed mouth", 3))
            key = self.plugin.store.get_source(failed["run_id"])["asset_id"]
            foreign = harness.Event(origin="different", message_id="elsewhere")
            foreign.text = "/nai_emotion " + key + " 惊讶"
            error, = [r async for r in self.plugin.emotion_command(foreign, key + " 惊讶")]
            self.assertIn("当前会话", error)
            await self.plugin.emotion_reply(event)
            post.assert_awaited_once()
