"""Seed-only generation uses the parent's submitted snapshot and persisted inputs."""

import json
from copy import deepcopy
from unittest.mock import Mock

from PIL import Image

import test_m1 as harness
from test_background import cutout


class RerollTests(harness.PluginFixture):
    def reply(self, caption, message_id="reroll", **kwargs):
        event = harness.Event(message_id=message_id, **kwargs)
        event.components = [harness.Reply([harness.Plain(caption)], sender_id="fixture-bot")]
        event.text, event.stop_event = "只换种子，再画一张", Mock()
        return event

    def assert_only_seed(self, first, second):
        updated = deepcopy(second)
        new_seed = updated["parameters"]["seed"]
        self.assertIn(new_seed, range(2**32))
        self.assertNotEqual(new_seed, first["parameters"]["seed"])
        updated["parameters"]["seed"] = first["parameters"]["seed"]
        self.assertEqual(updated, first)
        return new_seed

    async def test_dual_template_snapshot_parent_chain_and_dedup(self):
        character = harness.Event(message_id="B")
        self.upstream.return_value = cutout((169, 95, 37), (1216, 832), False)
        base = json.loads(await self.plugin.nai_generate(character, "B"))
        self.upstream.return_value = cutout((70, 70, 70), (1216, 832), False)
        sketch = json.loads(await self.plugin.nai_generate(harness.Event(message_id="sketch"), "linework"))
        style_path = self.plugin.store.image_path(sketch["run_id"])
        event = self.reply(character.sent[0][1], message_id="dual")
        event.components.append(harness.ChatImage(style_path))
        self.upstream.return_value = harness.PNG
        dual = json.loads(await self.plugin.nai_dual_reference(event, "pier", same_outfit=True))
        name = "B图女孩·草稿"
        self.plugin.templates.save(name, 0, dual["run_id"], {"prompt": "{{scene}}"})
        parent_event = harness.Event(message_id="half")
        parent = json.loads(await self.plugin.nai_from_template(
            parent_event, name, {"scene": "pier"}, overrides={"style_strength": 0.5, "seed": 2062678756}))
        baseline_wire = deepcopy(self.upstream.await_args.args[1])
        baseline = self.plugin.store.get(parent["run_id"])["payload"]
        self.plugin.templates.save(name, 1, None, {"style_strength": 3, "same_outfit": False})
        self.plugin.store.archive_template(self.plugin.owner, name, 2)
        self.plugin.steps = 2
        request = self.reply(parent_event.sent[0][1])
        await self.plugin.reroll_reply(request)
        request.stop_event.assert_called_once()
        self.assertEqual(request.sent[0][0], harness.PNG)
        new_seed = self.assert_only_seed(baseline_wire, self.upstream.await_args.args[1])
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        # Redelivery after reload may have already lost the quoted message.
        request.components = []
        duplicate = json.loads(await self.plugin.nai_reroll(request))
        self.assertEqual(self.upstream.await_count, 5)
        self.web_request.query = {"run_id": duplicate["run_id"]}
        route = next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith("/runs/detail"))
        detail = (await route())["record"]
        self.assertEqual(detail["previous_run_id"], parent["run_id"])
        self.assertEqual(self.assert_only_seed(baseline, detail["payload"]), new_seed)
        self.assertEqual(detail["template"]["version"], 1)
        self.assertEqual(detail["template"]["source_run_id"], dual["run_id"])
        self.assertEqual(detail["template"]["overrides"], {"style_strength": 0.5, "seed": new_seed})
        self.assertTrue(detail["references"][0]["same_outfit"])
        self.assertEqual([(r["role"], r["parent_run_id"], r["strength"]) for r in detail["references"]],
                         [("character", base["run_id"], 1.0), ("style", sketch["run_id"], 0.5)])
        child = json.loads(await self.plugin.nai_reroll(self.reply(request.sent[0][1], "chain")))
        self.assertEqual(self.plugin.store.get(child["run_id"])["previous_run_id"], duplicate["run_id"])
        # Revise the reroll after reload, preserving its actual wire request and template trace.
        before = deepcopy(self.upstream.await_args.args[1])
        prompt = '背向镜头，手扶栏杆。\n海上有一艘名叫“Blue”的船。'
        revision = self.reply(child["run_id"], "revision")
        revision.text = "只改提示词：" + prompt
        await self.plugin.reprompt_reply(revision)
        revision.stop_event.assert_called_once()
        self.assertEqual(revision.sent[0][0], harness.PNG)
        expected = deepcopy(before)
        expected["input"] = expected["parameters"]["v4_prompt"]["caption"]["base_caption"] = prompt
        self.assertEqual(self.upstream.await_args.args[1], expected)
        count = self.upstream.await_count
        revision.components = []
        redelivery = json.loads(await self.plugin.nai_reprompt(revision, prompt))
        self.assertEqual(self.upstream.await_count, count)
        self.web_request.query = {"run_id": redelivery["run_id"]}
        revised = (await route())["record"]
        self.assertEqual(revised["previous_run_id"], child["run_id"])
        self.assertEqual(revised["references"], detail["references"])
        self.assertEqual(revised["template"]["overrides"], {
            "style_strength": 0.5, "seed": before["parameters"]["seed"], "prompt": prompt,
        })
        self.assertEqual(revised["template"]["variables"], {"scene": "pier"})
        self.assertEqual(self.plugin.store.get(child["run_id"])["payload"]["input"], before["input"])

    async def test_reprompt_preserves_legacy_payload_without_caption_mirror(self):
        parent = harness.Event(message_id="legacy")
        body = self.main.build_payload("原文", "负向", self.main.MODEL, 832, 1216, 20, 0)
        del body["parameters"]["v4_prompt"]
        row, _ = self.plugin.store.reserve(parent.unified_msg_origin, parent.sender, "legacy", body)
        self.plugin.store.complete(row["run_id"], harness.PNG)
        child = json.loads(await self.plugin.nai_reprompt(self.reply(row["run_id"]), "暮色中的海面"))
        self.assertEqual(self.upstream.await_args.args[1], {**body, "input": "暮色中的海面"})
        self.assertEqual(self.plugin.store.get(child["run_id"])["previous_run_id"], row["run_id"])

    async def test_reprompt_requires_text_and_local_generated_reply(self):
        parent = json.loads(await self.plugin.nai_generate(harness.Event(message_id="pier"), "pier"))
        for event, prompt, expected in [
            (self.reply(parent["run_id"]), "  ", "正向提示词"),
            (harness.Event(), "海", "请直接回复"),
            (self.reply(parent["run_id"], origin="other"), "海", "当前会话"),
        ]:
            result = json.loads(await self.plugin.nai_reprompt(event, prompt))
            self.assertIn(expected, result["message"])
            self.assertNotIn("run_id", result)
        self.upstream.assert_awaited_once()


    async def test_image_edit_reuses_archived_input_and_extra_noise_seed(self):
        original = self.plugin.store.images.parent / "photo.png"
        original.write_bytes(cutout((22, 50, 49), (1216, 832), False))
        event = harness.Event(message_id="edit")
        event.components = [harness.ChatImage(original)]
        parent = json.loads(await self.plugin.nai_edit(event, "orange umbrella"))
        control = deepcopy(self.upstream.await_args.args[1])
        self.assertEqual(control["action"], "img2img")
        original.unlink()
        child = json.loads(await self.plugin.nai_reroll(self.reply(event.sent[0][1])))
        self.assert_only_seed(control, self.upstream.await_args.args[1])
        self.assertEqual(self.plugin.store.get_source(parent["run_id"])["sha256"],
                         self.plugin.store.get_source(child["run_id"])["sha256"])

    async def test_inpaint_preserves_original_mask_and_composites_again(self):
        directory = self.plugin.store.images.parent
        source_file, mask_file = directory / "source.png", directory / "mask.png"
        Image.new("RGB", (96, 64), "white").save(source_file)
        mask = Image.new("L", (96, 64))
        mask.paste(255, (24, 16, 72, 48))
        mask.save(mask_file)
        scene = harness.Event(message_id="masked")
        scene.components = [harness.Reply([harness.ChatImage(source_file)]), harness.ChatImage(mask_file)]
        self.upstream.return_value = cutout((19, 53, 86), (1216, 832), False)
        parent = json.loads(await self.plugin.nai_inpaint(scene, "blue"))
        self.assertTrue(parent["sent_now"])
        wire = deepcopy(self.upstream.await_args.args[1])
        self.upstream.return_value = cutout((255, 0, 0), (1216, 832), False)
        request = self.reply(scene.sent[0][1])
        child = json.loads(await self.plugin.nai_reroll(request))
        self.assert_only_seed(wire, self.upstream.await_args.args[1])
        self.assertEqual(self.plugin.store.get_mask(child["run_id"])["asset_id"],
                         self.plugin.store.get_mask(parent["run_id"])["asset_id"])
        with Image.open(self.plugin.store.image_path(child["run_id"])) as result:
            self.assertEqual(result.size, (96, 64))
            self.assertEqual(result.convert("RGB").getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(result.convert("RGB").getpixel((48, 32)), (255, 0, 0))

    async def test_no_seed_foreign_or_missing_input_does_not_submit(self):
        owner = harness.Event(message_id="parent")
        parent = json.loads(await self.plugin.nai_generate(owner, "pier"))
        operation, _ = self.plugin.store.reserve(owner.unified_msg_origin, owner.sender, "director", {"action": "sketch"})
        self.plugin.store.complete(operation["run_id"], harness.PNG)
        for request, text in [
            (self.reply(owner.sent[0][1], origin="other"), "当前会话"),
            (self.reply(operation["run_id"]), "没有可复用的生成种子"),
            (harness.Event(), "请直接回复"),
            (self.reply("unrelated caption"), "未找到"),
            (self.reply(parent["run_id"] + " " + operation["run_id"]), "不同的图片编号"),
        ]:
            result = json.loads(await self.plugin.nai_reroll(request))
            self.assertIn(text, result["message"])
            self.assertNotIn("run_id", result)
        self.upstream.assert_awaited_once()
