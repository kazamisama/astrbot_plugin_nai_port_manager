import base64
import hashlib
import json
import sqlite3
from contextlib import closing
from io import BytesIO
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image, ImageDraw

import novelai
import test_m1 as harness


class InpaintTests(harness.PluginFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        directory = self.plugin.store.database.parent
        self.original = directory / "input.png"
        self.mask = directory / "mask.png"
        self.size = (201, 90)
        area = (37, 19, 110, 70)
        source = Image.new("RGB", self.size, "black")
        ImageDraw.Draw(source).rectangle(area, fill="white")
        source.save(self.original)
        mask = Image.new("L", self.size)
        ImageDraw.Draw(mask).rectangle(area, fill=255)
        mask.save(self.mask)
        output = BytesIO()
        Image.new("RGB", (1216, 832), "red").save(output, format="PNG")
        self.upstream_png = output.getvalue()

    def event(self, message_id="masked"):
        event = harness.Event(message_id=message_id)
        event.components = [
            harness.Reply([harness.ChatImage(self.original)], id="source-message"),
            harness.ChatImage(self.mask),
        ]
        return event

    def route(self, suffix):
        return next(handler for path, handler, *_ in self.plugin.context.registered_web_apis
                    if path.endswith(suffix))

    async def test_real_http_mask_alignment_and_both_original_files_across_reload(self):
        calls = []

        async def receive(request):
            calls.append(await request.json())
            return web.json_response({"images": [{"image": base64.b64encode(self.upstream_png).decode()}]}, status=201)

        app = web.Application()
        app.router.add_post("/ai/generate-image", receive)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "GENERATE_URL", str(server.make_url("/ai/generate-image"))))
        self.main.generate_image = novelai.generate_image
        source_bytes, mask_bytes = self.original.read_bytes(), self.mask.read_bytes()
        event = self.event()
        result = json.loads(await self.plugin.nai_edit(event, "red ceramic mug"))
        self.assertTrue(result["sent_now"])
        payload, = calls
        self.assertEqual((payload["model"], payload["action"]), (novelai.INPAINT_MODEL, "infill"))
        p = payload["parameters"]
        with Image.open(BytesIO(base64.b64decode(p["image"]))) as source:
            self.assertEqual(source.size, (p["width"], p["height"]))
            # Source padding is white. Locate only the interior rectangle inside the image content.
            y_mid = source.height // 2
            xs = [x for x in range(source.width) if source.getpixel((x, y_mid))[0] >= 128]
            x_mid = xs[len(xs) // 2]
            ys = [y for y in range(source.height) if source.getpixel((x_mid, y))[0] >= 128
                  and source.getpixel((5, y))[0] < 128]
            expected_box = min(xs), min(ys), max(xs) + 1, max(ys) + 1
        with Image.open(BytesIO(base64.b64decode(p["mask"]))) as mask:
            self.assertEqual(mask.size, (p["width"] // 8, p["height"] // 8))
            self.assertEqual(mask.mode, "RGBA")
            self.assertEqual({color for count, color in mask.getcolors()},
                             {(0, 0, 0, 0), (255, 255, 255, 255)})
            box = mask.getchannel("A").getbbox()
            self.assertTrue(all(abs(pixel - cell * 8) <= 8 for pixel, cell in zip(expected_box, box)))
            self.assertEqual(mask.getpixel((mask.width // 2, 0))[3], 0)
        with Image.open(BytesIO(event.sent[0][0])) as delivered:
            self.assertEqual(delivered.size, self.size)
            expected = Image.new("RGB", self.size, "black")
            with Image.open(BytesIO(mask_bytes)) as original_mask:
                expected.paste("red", (0, 0, *self.size), original_mask)
            self.assertEqual(delivered.convert("RGB").tobytes(), expected.tobytes())
        self.original.unlink()
        self.mask.unlink()
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        again = json.loads(await self.plugin.nai_inpaint(event, "retry"))
        self.assertEqual(again["run_id"], result["run_id"])
        self.assertEqual(len(calls), 1)
        self.web_request.query = {"run_id": result["run_id"]}
        row = (await self.route("/detail")())["record"]
        self.assertEqual(row["source"]["message_id"], "source-message")
        self.assertEqual(row["mask"]["message_id"], "masked")
        for role, original in [("source", source_bytes), ("mask", mask_bytes)]:
            path, _ = await self.route("/" + role)()
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(row[role]["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(row["payload"]["parameters"]["mask"], row["mask"]["asset_id"])
        self.assertNotIn(p["mask"], json.dumps(row))
        self.web_request.username = "stranger"
        self.assertEqual((await self.route("/mask")())[0], 403)
        self.assertEqual((await self.route("/source")())[0], 403)

    async def test_strict_mode_fails_before_submission_for_bad_or_ambiguous_inputs(self):
        for components in (
            [harness.ChatImage(self.mask)],
            [harness.Reply([harness.ChatImage(self.original)])],
            [harness.Reply([]), harness.ChatImage(self.mask)],
            self.event().components + [harness.ChatImage(self.mask)],
            [harness.Reply([harness.ChatImage(self.original)] * 2), harness.ChatImage(self.mask)],
        ):
            event = self.event()
            event.components = components
            self.assertNotIn("run_id", json.loads(await self.plugin.nai_inpaint(event, "change mug")))
        for invalid in (Image.new("L", (11, 8)), Image.new("L", self.size),
                        Image.new("L", self.size, 255), Image.new("RGB", self.size, "blue")):
            invalid.save(self.mask)
            self.assertNotIn("run_id", json.loads(await self.plugin.nai_edit(self.event(), "change mug")))
        self.upstream.assert_not_awaited()
        self.assertEqual(self.plugin.store.list_recent(), [])

    async def test_wrong_upstream_size_keeps_inputs_and_does_not_send_or_retry(self):
        event = self.event()
        first = json.loads(await self.plugin.nai_inpaint(event, "a different mug"))
        self.assertEqual(first["status"], "unknown")
        self.assertFalse(event.sent)
        self.assertIsNotNone(self.plugin.store.get_mask(first["run_id"]))
        again = json.loads(await self.plugin.nai_inpaint(event, "retry"))
        self.assertEqual(again["run_id"], first["run_id"])
        self.upstream.assert_awaited_once()

    async def test_alpha_mask_parent_provenance_and_unmasked_legacy_record(self):
        first = harness.Event(message_id="first")
        self.upstream.return_value = self.original.read_bytes()
        parent = json.loads(await self.plugin.nai_generate(first, "mug"))
        await self.plugin.terminate()
        with closing(sqlite3.connect(self.plugin.store.database)) as db:
            db.execute("DROP TABLE edit_masks")
        self.plugin = await self.load_instance()
        self.web_request.query = {"run_id": parent["run_id"]}
        self.assertIsNone((await self.route("/detail")())["record"]["mask"])
        self.assertEqual((await self.route("/mask")())[0], 404)
        transparent = Image.new("RGBA", self.size, (255, 255, 255, 0))
        ImageDraw.Draw(transparent).rectangle((37, 19, 110, 70), fill=(0, 0, 0, 255))
        transparent.save(self.mask)
        event = self.event()
        event.components[0] = harness.Reply([harness.Plain(first.sent[0][1])], sender_id="fixture-bot")
        event.components[1] = harness.File(self.mask)
        self.upstream.return_value = self.upstream_png
        replies = [part async for part in self.plugin.inpaint_command(event, "a blue mug")]
        self.assertFalse(replies)
        record = self.plugin.store.list_recent(1)[0]
        self.assertEqual(self.plugin.store.get_source(record["run_id"])["parent_run_id"], parent["run_id"])
        self.assertIsNotNone(self.plugin.store.get_mask(record["run_id"]))
        with Image.open(BytesIO(base64.b64decode(self.upstream.await_args.args[1]["parameters"]["mask"]))) as mask:
            self.assertEqual(mask.getchannel("A").getextrema(), (0, 255))
        event.unified_msg_origin = "other-room"
        self.assertNotIn("run_id", json.loads(await self.plugin.nai_inpaint(event, "a blue mug")))
        self.assertEqual(self.upstream.await_count, 2)
