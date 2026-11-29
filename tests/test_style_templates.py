"""Versioned V5 style templates retain their reference and generation lineage."""

import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock

from PIL import Image

import test_m1 as harness


class StyleTemplateTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def save(self, **data):
        self.web_request.json = AsyncMock(return_value=data)
        return await self.route("/templates/save")()

    async def make_source(self):
        path = self.plugin.store.images.parent / "style.jpg"
        Image.new("RGB", (140, 170), "coral").save(path)
        event = harness.Event(message_id="source")
        event.components = [harness.ChatImage(path)]
        row = json.loads(await self.plugin.nai_style(event, "umbrella", 1.0, 11))
        return row["run_id"], path.read_bytes()

    async def test_scene_reply_resolves_v1_after_reload_and_revision(self):
        source_run, original = await self.make_source()
        source = self.plugin.store.get_source(source_run)
        name = "雨天插画"
        saved = await self.save(name=name, source_run_id=source_run, recipe={"prompt": "{{subject}}, linework"})
        self.assertEqual(saved["reference"], {"asset_id": source["asset_id"], "strength": 1.0})
        self.assertIsNone(saved["recipe"]["seed"])
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        event = harness.Event(message_id="cyclist")
        event.text = "用雨天插画模板，画一个骑车经过花店的女孩"
        event.stop_event = Mock()
        await self.plugin.template_scene_reply(event)
        event.stop_event.assert_called_once()
        wire = self.upstream.await_args.args[1]
        self.assertEqual(wire["input"], "一个骑车经过花店的女孩, linework")
        self.assertEqual(wire["parameters"]["director_reference_strength_values"], [1.0])
        self.assertNotIn("image", wire["parameters"])
        encoded, = wire["parameters"]["director_reference_images"]
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as img, Image.open(BytesIO(original)) as ref:
            self.assertEqual(img.getpixel((0, 0)), (*ref.getpixel((0, 0)), 255))
        row = self.plugin.store.get_for_message(event.unified_msg_origin, "100", "cyclist")
        self.assertEqual(row["payload"]["parameters"]["director_reference_images"], [source["asset_id"]])
        await self.save(name=name, expected_version=1, recipe={"seed": 7, "reference_strength": 2.5})
        v2 = json.loads(await self.plugin.nai_from_template(harness.Event(message_id="v2"), name, {"subject": "tulips"}))
        self.assertEqual(v2["status"], "succeeded")
        params = self.upstream.await_args.args[1]["parameters"]
        self.assertEqual((params["seed"], params["director_reference_strength_values"]), (7, [2.5]))
        self.web_request.query = {"run_id": row["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        self.assertEqual(detail["template"]["version"], 1)
        self.assertEqual(detail["template"]["source_run_id"], source_run)
        self.assertTrue(detail["template"]["can_open"])
        self.assertEqual(detail["template"]["reference"], saved["reference"])
        self.assertEqual(detail["source"]["role"], "style")
        self.assertEqual(detail["template"]["variables"], {"subject": "一个骑车经过花店的女孩"})
        downloaded, _ = await self.route("/runs/source")()
        self.assertEqual(downloaded.read_bytes(), original)
        replay = json.loads(await self.plugin.nai_from_template(event, name, {}))
        self.assertEqual(replay["run_id"], row["run_id"])
        self.assertEqual(self.upstream.await_count, 3)

    async def test_wrong_chat_unusable_assets_and_model_overrides_do_not_submit(self):
        source_run, _ = await self.make_source()
        opts = {"name": "画风", "source_run_id": source_run}
        for edits in ({"model": "nai-diffusion-4-5-full"}, {"reference_strength": 9}):
            self.assertEqual((await self.save(**opts, recipe=edits))[0], 400)
        await self.save(**opts, recipe={"prompt": "{{scene}}"})
        for event, reason, overrides in [
            (harness.Event(origin="another-room"), "来源会话", {}),
            (harness.Event(), "强度", {"reference_strength": -1}),
            (harness.Event(), "V5", {"model": "nai-diffusion-4-5-full"}),
        ]:
            result = json.loads(await self.plugin.nai_from_template(event, "画风", {"scene": "rain"}, overrides=overrides))
            self.assertIn(reason, result["message"])
        source = self.plugin.store.get_source(source_run)
        path = self.plugin.store.images / source["filename"]
        path.write_bytes(harness.PNG)
        failed = json.loads(await self.plugin.nai_from_template(harness.Event(), "画风", {"scene": "flowers"}))
        self.assertIn("哈希", failed["message"])
        path.unlink()
        failed = json.loads(await self.plugin.nai_from_template(harness.Event(), "画风", {"scene": "flowers"}))
        self.assertIn("缺失", failed["message"])
        self.upstream.assert_awaited_once()
