"""Dual reference templates retain input roles, per-run overrides and immutable versions."""

import json
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import test_m1 as harness
from test_background import cutout


class DualTemplateTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def request(self, path, **body):
        self.web_request.json = AsyncMock(return_value=body)
        return await self.route("/templates/" + path)()

    async def baseline(self):
        char_event = harness.Event(message_id="char")
        self.upstream.return_value = cutout((155, 70, 55), (1216, 832), False)
        character = json.loads(await self.plugin.nai_generate(char_event, "portrait"))
        sketch_bytes = cutout((55, 55, 55), (1216, 832), False)
        self.upstream.return_value = sketch_bytes
        sketch = json.loads(await self.plugin.nai_generate(harness.Event(message_id="sketch"), "pencil"))
        path = self.plugin.store.images.parent / "sketch.png"
        path.write_bytes(sketch_bytes)
        event = harness.Event(message_id="control")
        event.components = [harness.Reply([harness.Plain(char_event.sent[0][1])], sender_id="fixture-bot"),
                            harness.ChatImage(path)]
        self.upstream.return_value = harness.PNG
        result = json.loads(await self.plugin.nai_dual_reference(event, "pier", seed=2062678756, same_outfit=True))
        return character, sketch, result

    async def test_saved_pair_reloads_and_changes_only_style_strength(self):
        char, sketch, control = await self.baseline()
        wire = deepcopy(self.upstream.await_args.args[1])
        name = "B图女孩·草稿"
        form = {"name": name, "source_run_id": control["run_id"], "recipe": {"prompt": "{{scene}}, very aesthetic, masterpiece, no text"}}
        saved = await self.request("save", **form)
        self.assertIsNone(saved["recipe"]["seed"])
        self.assertEqual(saved["reference"]["character"]["asset_id"], char["asset_id"])
        self.assertEqual(saved["reference"]["style"]["asset_id"], sketch["asset_id"])
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        event = harness.Event(message_id="half")
        event.text = "用B图女孩·草稿模板，pier --style-strength 0.5 --seed 2062678756"
        event.stop_event = Mock()
        await self.plugin.template_scene_reply(event)
        event.stop_event.assert_called_once()
        wire["parameters"]["director_reference_strength_values"][1] = 0.5
        self.assertEqual(self.upstream.await_args.args[1], wire)
        result = self.plugin.store.get_for_message(event.unified_msg_origin, "100", "half")
        v2 = await self.request("save", name=name, expected_version=1,
                                recipe={"style_strength": 2.0, "character_strength": 1.5, "same_outfit": False})
        self.assertEqual(v2["recipe"]["style_strength"], 2.0)
        self.web_request.query = {"run_id": result["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        trace = detail["template"]
        self.assertEqual((trace["version"], trace["source_run_id"]), (1, control["run_id"]))
        self.assertEqual(trace["reference"], saved["reference"])
        self.assertEqual(trace["overrides"], {"style_strength": 0.5, "seed": 2062678756})
        self.assertEqual(detail["payload"]["parameters"]["director_reference_images"], [char["asset_id"], sketch["asset_id"]])
        self.assertEqual([(r["role"], r["parent_run_id"], r["strength"]) for r in detail["references"]],
                         [("character", char["run_id"], 1.0), ("style", sketch["run_id"], 0.5)])
        self.assertTrue(detail["references"][0]["same_outfit"])
        self.assertEqual(json.loads(await self.plugin.nai_from_template(event, name, {}))["run_id"], result["run_id"])
        self.assertEqual(self.upstream.await_count, 4)

    async def test_rejects_bad_overrides_scope_and_damaged_second_reference(self):
        _, sketch, control = await self.baseline()
        name = "pair"
        await self.request("save", name=name, source_run_id=control["run_id"], recipe={"prompt": "{{scene}}"})
        for overrides in ({"style_strength": -1}, {"character_strength": 6}, {"reference_strength": 1},
                          {"same_outfit": 1}, {"model": "nai-diffusion-4-5-full"}):
            result = json.loads(await self.plugin.nai_from_template(harness.Event(), name, {"scene": "pier"}, overrides=overrides))
            self.assertNotIn("run_id", result)
        result = json.loads(await self.plugin.nai_from_template(harness.Event(origin="another"), name, {"scene":"pier"}))
        self.assertIn("来源会话", result["message"])
        self.plugin.store.image_path(sketch["run_id"], sketch["asset_id"]).write_bytes(harness.PNG)
        failed = json.loads(await self.plugin.nai_from_template(harness.Event(), name, {"scene": "pier"}))
        self.assertIn("哈希", failed["message"])
        self.assertEqual(self.upstream.await_count, 3)
