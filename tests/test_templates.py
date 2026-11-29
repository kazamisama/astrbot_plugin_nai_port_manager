import asyncio
import json
from unittest.mock import AsyncMock, patch

import novelai
import test_m1 as harness


class TemplateTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def post(self, action, data):
        self.web_request.json = AsyncMock(return_value=data)
        return await self.route("/templates/" + action)()

    async def get(self, action, **query):
        self.web_request.query = query
        return await self.route("/templates/" + action)()

    def seed_record(self, origin="qq:group:cats", sender="100", action="generate"):
        body = novelai.build_payload("portrait, {{watercolor}}", "blurry", novelai.V5_MODEL, 832, 1216, 23, 1234)
        body["parameters"].update(scale=7.5, cfg_rescale=0.1, sampler="k_euler")
        body["action"] = action
        row, _ = self.plugin.store.reserve(origin, sender, "seed-"+action, body)
        self.plugin.store.complete(row["run_id"], harness.PNG)
        return row["run_id"], body

    async def test_save_preview_generate_revise_archive_and_reload(self):
        source_id, original = self.seed_record()
        draft = await self.get("draft", source_run_id=source_id)
        self.assertIsNone(draft["recipe"]["seed"])
        self.assertEqual(draft["original_seed"], 1234)
        recipe = draft["recipe"] | {"prompt": "{{subject}}, " + draft["recipe"]["prompt"],
                                    "negative_prompt": "{{avoid}}, blurry"}
        values = {"subject": "violinist", "avoid": "text"}
        form = {"name": "雨夜画室", "source_run_id": source_id, "recipe": recipe}
        preview = (await self.post("preview", form | {"variables": values}))["recipe"]
        self.assertEqual(preview["prompt"], "violinist, portrait, {{watercolor}}")
        self.assertEqual(preview["negative_prompt"], "text, blurry")
        saved = await self.post("save", form)
        self.assertEqual((saved["version"], saved["variables"]), (1, ["subject", "avoid"]))
        self.upstream.assert_not_awaited()
        self.config["generation"]["model"] = novelai.MODEL
        event = harness.Event(message_id="new")
        with patch.object(self.main.secrets, "randbits", return_value=987):
            result = json.loads(await self.plugin.nai_from_template(event, "雨夜画室", values, overrides={"steps": 27}))
        self.assertTrue(result["sent_now"])
        p = self.upstream.await_args.args[1]
        self.assertEqual(p["input"], p["parameters"]["v4_prompt"]["caption"]["base_caption"])
        self.assertEqual(p["parameters"]["v4_negative_prompt"]["caption"]["base_caption"], "text, blurry")
        expected = dict(original["parameters"])
        for key in ("sampler", "cfg_rescale", "noise_schedule", "scale", "width", "height", "params_version"):
            self.assertEqual(p["parameters"][key], expected[key])
        self.assertEqual((p["model"], p["parameters"]["steps"], p["parameters"]["seed"]),
                         (novelai.V5_MODEL, 27, 987))
        updated = await self.post("save", {"name": "雨夜画室", "expected_version": 1,
                                          "recipe": {"prompt": "oil portrait of {{subject}}", "seed": 0}})
        self.assertEqual(updated["version"], 2)
        replies = [r async for r in self.plugin.template_command(harness.Event(message_id="v2"),
                   '雨夜画室 {"subject": "black cat", "avoid": "text"}')]
        self.assertEqual(replies, [])
        self.assertEqual(self.upstream.await_args.args[1]["parameters"]["seed"], 0)
        self.assertEqual(self.upstream.await_args.args[1]["input"], "oil portrait of black cat")
        await self.post("archive", {"name": "雨夜画室", "expected_version": 2})
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        self.web_request.query = {"run_id": result["run_id"]}
        historic = (await self.route("/runs/detail")())["record"]
        self.assertEqual(historic["payload"], p)
        self.assertEqual(historic["template"]["recipe"]["prompt"], recipe["prompt"])
        self.assertEqual(historic["template"]["source_run_id"], source_id)
        self.assertEqual(historic["template"]["version"], 1)
        self.assertEqual(historic["template"]["variables"], values)
        self.assertEqual(historic["template"]["overrides"], {"steps": 27})
        self.assertEqual((await self.get("get", name="雨夜画室", version="1"))["recipe"], recipe)
        duplicate = json.loads(await self.plugin.nai_from_template(event, "雨夜画室", {}))
        self.assertEqual(duplicate["run_id"], result["run_id"])
        refused = json.loads(await self.plugin.nai_from_template(harness.Event(), "雨夜画室", values))
        self.assertIn("归档", refused["message"])
        self.assertEqual(self.upstream.await_count, 2)

    async def test_missing_unknown_and_invalid_parameters_never_submit(self):
        await self.post("save", {"name": "头像", "recipe": {"prompt": "portrait of {{subject}}"}})
        for values, overrides, reason in [({}, {}, "subject"), ({"subject": "  "}, {}, "subject"),
                ({"subject": "cat", "typo": "x"}, {}, "typo"), ({"subject": "cat"}, {"seed": -1}, "种子"),
                ({"subject": "cat"}, {"action": "infill"}, "未知字段")]:
            out = json.loads(await self.plugin.nai_from_template(harness.Event(), "头像", values, overrides=overrides))
            self.assertIn(reason, out["message"])
        status, message = await self.post("preview", {"name": "头像", "expected_version": 1, "variables": {}})
        self.assertEqual(status, 400)
        self.assertIn("subject", message)
        self.assertEqual(self.plugin.store.list_recent(), [])
        self.upstream.assert_not_awaited()

    async def test_chat_save_permissions_and_parallel_edits(self):
        local = harness.Event()
        run, _ = self.seed_record()
        created = json.loads(await self.plugin.nai_template(local, "save", "水彩", {"run_id": run}))
        self.assertEqual(created["version"], 1)
        for event in (harness.Event(origin="qq:group:other"), harness.Event(sender="other")):
            reply = await self.plugin.nai_template(event, "save", "越界", {"run_id": run})
            self.assertNotIn('"version"', reply)
        result = await asyncio.gather(*[
            self.plugin.nai_template(local, "update", "水彩", {"version": 1, "recipe": {"steps": n}})
            for n in (20, 21)])
        self.assertEqual(sum('"version": 2' in x for x in result), 1)
        self.assertTrue(any("刷新" in x for x in result))
        self.assertEqual((await self.get("get", name="水彩", version="1"))["latest_version"], 2)
        bad, _ = self.seed_record(action="upscale")
        self.assertEqual((await self.get("draft", source_run_id=bad))[0], 400)
        other, _ = self.seed_record(sender="other")
        self.assertEqual((await self.get("draft", source_run_id=other))[0], 400)
        self.web_request.username = "other"
        for action in ("save", "preview", "archive"):
            self.assertEqual((await self.post(action, {}))[0], 403)
        self.assertEqual((await self.get("list"))[0], 403)
        self.upstream.assert_not_awaited()
