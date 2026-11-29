"""Single-image V5 style references through chat, storage, and Dashboard."""

import base64
import hashlib
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock

from PIL import Image

import novelai
import test_m1 as harness


class StyleReferenceTests(harness.PluginFixture):
    async def test_reply_keeps_original_and_sends_only_bucketed_style_reference(self):
        path = self.plugin.store.images.parent / "ref.jpg"
        Image.new("RGB", (2020, 1619), "#ec8c68").save(path, quality=90)
        event = harness.Event(message_id="style")
        event.components = [harness.Reply([harness.ChatImage(path)], id="reference-message")]
        event.text = "参考这张图的画风，画一个女孩 --seed 3647824445 --strength 1.6"
        event.stop_event = Mock()
        await self.plugin.style_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], harness.PNG)
        wire = self.upstream.await_args.args[1]
        params = wire["parameters"]
        self.assertEqual((wire["action"], wire["model"]), ("generate", novelai.V5_MODEL))
        self.assertEqual((params["width"], params["height"]), (self.plugin.width, self.plugin.height))
        self.assertNotIn("image", params)
        self.assertEqual(wire["input"], "画一个女孩, " + novelai.V5_QUALITY)
        self.assertEqual(params["v4_prompt"]["caption"]["base_caption"], wire["input"])
        self.assertEqual((params["seed"], params["director_reference_strength_values"]), (3647824445, [1.6]))
        self.assertEqual(params["director_reference_descriptions"][0]["caption"]["base_caption"], "style")
        with Image.open(BytesIO(base64.b64decode(params["director_reference_images"][0]))) as image:
            self.assertEqual(image.size, (1152, 896))
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        replay = json.loads(await self.plugin.nai_style(event, "other prompt"))
        self.upstream.assert_awaited_once()
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"run_id": replay["run_id"]}
        record = (await routes["runs/detail"]())["record"]
        key = "src_" + hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual((record["source"]["asset_id"], record["source"]["role"]), (key, "style"))
        self.assertEqual(record["source"]["message_id"], "reference-message")
        self.assertEqual(record["payload"]["parameters"]["director_reference_images"], [key])
        self.assertEqual(self.plugin.templates.draft(replay["run_id"])["reference"]["asset_id"], key)
        original, _ = await routes["runs/source"]()
        self.assertEqual(original.read_bytes(), path.read_bytes())
        self.web_request.query = {"asset_id": key}
        preview = (await routes["gallery/preview"]())["preview"]
        self.assertEqual((preview["width"], preview["height"]), (2020, 1619))
        foreign = harness.Event(origin="elsewhere", message_id="cross-chat")
        foreign.text = f"/nai_style {key} new scene"
        note, = [m async for m in self.plugin.style_command(foreign, f"{key} new scene")]
        self.assertIn("当前会话", note)
        self.upstream.assert_awaited_once()

    async def test_missing_input_invalid_options_and_ambiguous_images(self):
        event = harness.Event()
        event.stop_event, event.send = Mock(), AsyncMock()
        for text, expected in (("参考这张图的画风", "描述新画面"), ("参考这张图的画风，雨夜", "请回复一张图"),
                               ("参考这张图的画风，城市 --seed 4294967296", "种子"),
                               ("参考这张图的画风，城市 --strength bad", "参数示例")):
            event.text = text
            await self.plugin.style_reply(event)
            self.assertIn(expected, event.send.await_args.args[0])
        result = json.loads(await self.plugin.nai_style(event, "cat", strength=6))
        self.assertIn("强度", result["message"])
        event.components = [harness.Reply([harness.ChatImage("first")]), harness.ChatImage("second")]
        result = json.loads(await self.plugin.nai_style(event, "night"))
        self.assertIn("一张", result["message"])
        self.upstream.assert_not_awaited()
        self.assertEqual(self.plugin.store.list_recent(), [])

    async def test_reference_can_be_existing_output_and_command_strips_its_id(self):
        initial = json.loads(await self.plugin.nai_generate(harness.Event(message_id="parent"), "painting"))
        event = harness.Event(message_id="child")
        event.text = "/nai_style " + initial["asset_id"] + " a lighthouse"
        self.assertEqual([m async for m in self.plugin.style_command(event, event.text.split(" ", 1)[1])], [])
        row = self.plugin.store.get_for_message(event.unified_msg_origin, event.sender, "child")
        self.assertEqual(self.plugin.store.get_source(row["run_id"])["parent_run_id"], initial["run_id"])
        self.assertEqual(row["payload"]["parameters"]["director_reference_strength_values"], [1.0])
        self.assertEqual(row["payload"]["input"], "a lighthouse, " + novelai.V5_QUALITY)
