"""V5 character reference through chat and the Dashboard, including outfit selection."""

import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock

from PIL import Image

import novelai
import test_m1 as harness
from test_background import cutout


class CharacterReferenceTests(harness.PluginFixture):
    async def test_character_reply_uses_parent_once_and_keeps_original(self):
        original = cutout((76, 107, 124), (1216, 832), False)
        self.upstream.return_value = original
        base_event = harness.Event(message_id="B")
        base = json.loads(await self.plugin.nai_generate(base_event, "umbrella"))
        self.upstream.return_value = harness.PNG
        event = harness.Event(message_id="bookshop")
        event.components = [harness.Reply([harness.Plain(base_event.sent[0][1])], sender_id="fixture-bot")]
        event.text = "参考这个角色，画她穿深蓝针织衫坐在书店窗边看书。"
        event.stop_event = Mock()
        await self.plugin.character_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], harness.PNG)
        body = self.upstream.await_args.args[1]
        params = body["parameters"]
        self.assertEqual((body["action"], body["model"]), ("generate", novelai.V5_MODEL))
        self.assertNotIn("image", params)
        self.assertEqual(params["director_reference_descriptions"], [
            {"caption": {"base_caption": "character", "char_captions": []}, "legacy_uc": False}
        ])
        self.assertEqual(params["director_reference_strength_values"], [1.0])
        self.assertEqual(params["director_reference_secondary_strength_values"], [0.0])
        encoded, = params["director_reference_images"]
        with Image.open(BytesIO(base64.b64decode(encoded))) as sent, Image.open(BytesIO(original)) as source:
            self.assertEqual(sent.size, (1216, 832))
            self.assertEqual(sent.convert("RGBA").tobytes(), source.convert("RGBA").tobytes())
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        replay = json.loads(await self.plugin.nai_character(event, "different prompt"))
        self.assertEqual(self.upstream.await_count, 2)
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"run_id": replay["run_id"]}
        detail = (await routes["runs/detail"]())["record"]
        ref = detail["source"]
        self.assertEqual((ref["asset_id"], ref["parent_run_id"], ref["role"], ref["same_outfit"]),
                         (base["asset_id"], base["run_id"], "character", False))
        self.assertEqual(detail["payload"]["parameters"]["director_reference_images"], [base["asset_id"]])
        download, _ = await routes["runs/source"]()
        self.assertEqual(download.read_bytes(), original)

    async def test_keep_outfit_and_options_from_command_and_tool(self):
        original = harness.Event(message_id="parent")
        base = json.loads(await self.plugin.nai_generate(original, "portrait"))
        event = harness.Event(message_id="keep")
        args = base["asset_id"] + " garden --same-outfit --seed 0 --strength 2.5"
        event.text = "/nai_character " + args
        self.assertEqual([m async for m in self.plugin.character_command(event, args)], [])
        params = self.upstream.await_args.args[1]["parameters"]
        self.assertEqual(params["director_reference_descriptions"][0]["caption"]["base_caption"], "character_mainoutfit")
        self.assertEqual((params["director_reference_strength_values"], params["seed"]), ([2.5], 0))
        other = harness.Event(message_id="tool")
        other.components = [harness.Reply([harness.Plain(original.sent[0][1])], sender_id="fixture-bot")]
        result = json.loads(await self.plugin.nai_character(other, "garden", same_outfit=True))
        self.web_request.query = {"run_id": result["run_id"]}
        route = next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith("runs/detail"))
        self.assertTrue((await route())["record"]["source"]["same_outfit"])

    async def test_character_template_reuses_original_and_pins_outfit_version(self):
        original = cutout((190, 110, 82), (1216, 832), False)
        self.upstream.return_value = original
        base = json.loads(await self.plugin.nai_generate(harness.Event(message_id="B"), "coral raincoat"))
        self.upstream.return_value = harness.PNG
        bookshop = harness.Event(message_id="bookshop")
        bookshop.text = "/nai_character " + base["asset_id"] + " navy sweater"
        row = json.loads(await self.plugin.nai_character(bookshop, "navy sweater"))
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"source_run_id": row["run_id"]}
        draft = await routes["templates/draft"]()
        self.assertEqual(draft["reference"]["asset_id"], base["asset_id"])
        self.assertFalse(draft["recipe"]["same_outfit"])
        name = "B图女孩"
        form = {"name": name, "source_run_id": row["run_id"], "recipe": {"prompt": "{{scene}}", "same_outfit": True}}
        self.web_request.json = AsyncMock(return_value=form)
        saved = await routes["templates/save"]()
        self.assertIsNone(saved["recipe"]["seed"])
        self.assertTrue(saved["reference"]["same_outfit"])
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        event = harness.Event(message_id="pier")
        event.stop_event = Mock()
        event.text = "用B图女孩模板，画她站在海边栈桥上看海。"
        await self.plugin.template_scene_reply(event)
        event.stop_event.assert_called_once()
        wire = self.upstream.await_args.args[1]["parameters"]
        self.assertEqual(wire["director_reference_descriptions"][0]["caption"]["base_caption"], "character_mainoutfit")
        self.assertEqual(wire["director_reference_strength_values"], [1.0])
        with Image.open(BytesIO(base64.b64decode(wire["director_reference_images"][0]))) as sent:
            self.assertEqual(sent.getpixel((0, 0)), (190, 110, 82, 255))
        outcome = self.plugin.store.get_for_message(event.unified_msg_origin, "100", "pier")
        self.assertEqual(outcome["payload"]["parameters"]["director_reference_images"], [base["asset_id"]])
        self.plugin.templates.save(name, 1, None, {"same_outfit": False})
        latest = self.plugin.templates.get(name)["body"]["parameters"]["director_reference_descriptions"][0]
        self.assertEqual(latest["caption"]["base_caption"], "character")
        routes = {"/".join(path.split("/")[-2:]): fn for path, fn, *_ in self.plugin.context.registered_web_apis}
        self.web_request.query = {"run_id": outcome["run_id"]}
        record = (await routes["runs/detail"]())["record"]
        self.assertEqual(record["source"]["parent_run_id"], base["run_id"])
        self.assertEqual(record["template"]["source_run_id"], row["run_id"])
        self.assertEqual(record["template"]["version"], 1)
        self.assertTrue(record["template"]["reference"]["same_outfit"])
        self.assertTrue(record["source"]["same_outfit"])
        download, _ = await routes["runs/source"]()
        self.assertEqual(download.read_bytes(), original)
        for opts, reason in [({"same_outfit": "false"}, "布尔值"), ({"model": novelai.MODEL}, "V5")]:
            result = json.loads(await self.plugin.nai_from_template(
                harness.Event(message_id="invalid"), name, {"scene": "test"}, overrides=opts))
            self.assertIn(reason, result["message"])
        self.assertEqual(self.upstream.await_count, 3)

    async def test_missing_input_conflicting_images_and_bad_options_never_submit(self):
        event = harness.Event()
        event.stop_event, event.send = Mock(), AsyncMock()
        for text, reason in [("参考这个角色", "描述新画面"), ("参考这个角色，书店", "请回复一张图"),
                             ("参考这个角色，书店 --strength 8", "强度")]:
            event.text = text
            await self.plugin.character_reply(event)
            self.assertIn(reason, event.send.await_args.args[0])
        error = json.loads(await self.plugin.nai_character(event, "bookshop", same_outfit="false"))
        self.assertIn("布尔值", error["message"])
        event.components = [harness.Reply([harness.ChatImage("first")]), harness.ChatImage("second")]
        error = json.loads(await self.plugin.nai_character(event, "bookshop"))
        self.assertIn("一张", error["message"])
        self.assertEqual(self.plugin.store.list_recent(), [])
        self.upstream.assert_not_awaited()
