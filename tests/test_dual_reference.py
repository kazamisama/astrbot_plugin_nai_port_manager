"""Two V5 references keep distinct roles on the wire, on disk and in Dashboard."""

import base64
import json
from copy import deepcopy
from io import BytesIO
from unittest.mock import AsyncMock, Mock

from PIL import Image

import test_m1 as harness
from test_background import cutout


class DualReferenceTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def test_pair_matches_control_and_survives_reload(self):
        char_bytes = cutout((191, 108, 82), (1216, 832), False)
        sketch_bytes = cutout((105, 105, 105), (1216, 832), False)
        self.upstream.return_value = char_bytes
        original = harness.Event(message_id="B")
        character = json.loads(await self.plugin.nai_generate(original, "B"))
        self.upstream.return_value = sketch_bytes
        sketch = json.loads(await self.plugin.nai_generate(harness.Event(message_id="sketch"), "sketch"))
        attached = self.plugin.store.images.parent / "attachment.png"
        attached.write_bytes(sketch_bytes)
        self.upstream.return_value = harness.PNG
        reply = harness.Reply([harness.Plain(original.sent[0][1])], sender_id="fixture-bot")
        single = harness.Event(message_id="single")
        single.components = [reply]
        control = json.loads(await self.plugin.nai_character(single, "on the pier", seed=2062678756, same_outfit=True))
        baseline = self.upstream.await_args.args[1]
        event = harness.Event(message_id="pair")
        event.components = [reply, harness.ChatImage(attached)]
        event.text = "角色看回复图，画风看附图，on the pier --strength 1 --style-strength 1.5 --same-outfit --seed 2062678756"
        event.stop_event = Mock()
        await self.plugin.dual_reference_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], harness.PNG)
        actual = deepcopy(self.upstream.await_args.args[1])
        p = actual["parameters"]
        self.assertEqual([ref["caption"]["base_caption"] for ref in p["director_reference_descriptions"]],
                         ["character_mainoutfit", "style"])
        self.assertEqual(p["director_reference_strength_values"], [1.0, 1.5])
        for encoded, expected in zip(p["director_reference_images"], (char_bytes, sketch_bytes), strict=True):
            with Image.open(BytesIO(base64.b64decode(encoded))) as sent, Image.open(BytesIO(expected)) as source:
                self.assertEqual(sent.convert("RGBA").tobytes(), source.convert("RGBA").tobytes())
        for key in p:
            if key.startswith("director_reference_"):
                self.assertEqual(len(p[key]), 2)
                p[key].pop()
        self.assertEqual(actual, baseline)
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        duplicate = json.loads(await self.plugin.nai_dual_reference(event, "anything"))
        self.assertEqual(self.upstream.await_count, 4)
        self.web_request.query = {"run_id": duplicate["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        refs = detail["references"]
        self.assertEqual(detail["payload"]["parameters"]["director_reference_images"],
                         [character["asset_id"], sketch["asset_id"]])
        self.assertTrue(refs[0]["same_outfit"])
        for ref, role, parent, contents in zip(refs, ("character", "style"), (character, sketch),
                                               (char_bytes, sketch_bytes), strict=True):
            self.assertEqual((ref["role"], ref["parent_run_id"], ref["asset_id"]),
                             (role, parent["run_id"], parent["asset_id"]))
            self.web_request.query = {"asset_id": ref["asset_id"]}
            path, _ = await self.route("/gallery/download")()
            self.assertEqual(path.read_bytes(), contents)
            self.assertIn(duplicate["run_id"], self.plugin.store.derived_runs(ref["asset_id"]))
        self.web_request.query = {"run_id": control["run_id"]}
        old = (await self.route("/runs/detail")())["record"]
        self.assertEqual(old["source"]["asset_id"], character["asset_id"])
        self.assertNotIn("references", old)

    async def test_two_uploads_and_scoped_lookup(self):
        a = self.plugin.store.images.parent / "a.png"
        b = self.plugin.store.images.parent / "b.png"
        a.write_bytes(cutout((80, 50, 30), (832, 1216), False))
        b.write_bytes(cutout((90, 90, 90), (832, 1216), False))
        event = harness.Event()
        event.components = [harness.Reply([harness.ChatImage(a)]), harness.File(b)]
        row = json.loads(await self.plugin.nai_dual_reference(event, "pier"))
        refs = self.plugin.store.get_references(row["run_id"])
        self.assertEqual([r["role"] for r in refs], ["character", "style"])
        for ref, original in zip(refs, (a, b), strict=True):
            self.assertIsNone(ref["parent_run_id"])
            asset = self.plugin.store.gallery_asset(ref["asset_id"])
            self.assertEqual((self.plugin.store.images / asset["filename"]).read_bytes(), original.read_bytes())
            self.assertIsNotNone(self.plugin.store.find_input(ref["asset_id"], event.unified_msg_origin, event.sender))
            self.assertIsNone(self.plugin.store.find_input(ref["asset_id"], "other", event.sender))

    async def test_missing_ambiguous_or_invalid_pair_does_not_submit(self):
        event = harness.Event()
        event.stop_event, event.send = Mock(), AsyncMock()
        ref = harness.ChatImage("not-read")
        reply = harness.Reply([ref])
        for parts in ([reply], [ref], [reply, ref, ref], [reply, reply, ref]):
            event.components = parts
            event.text = "角色看回复图，画风看附图，栈桥"
            await self.plugin.dual_reference_reply(event)
            self.assertIn("附上一张画风图", event.send.await_args.args[0])
        event.components = [harness.Reply([]), ref]
        failed = json.loads(await self.plugin.nai_dual_reference(event, "pier"))
        self.assertIn("被回复的角色图", failed["message"])
        for binding in ({"style_strength": -1}, {"character_strength": 6}, {"same_outfit": "false"}):
            failed = json.loads(await self.plugin.nai_dual_reference(event, "pier", **binding))
            self.assertNotIn("run_id", failed)
        self.assertEqual(self.plugin.store.list_recent(), [])
        self.upstream.assert_not_awaited()
