import base64
import hashlib
import json
import sqlite3
from contextlib import closing
from io import BytesIO
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

import novelai
import test_m1 as harness


class ReplyEditTests(harness.PluginFixture):
    def route(self, suffix):
        return next(handler for path, handler, *_ in self.plugin.context.registered_web_apis
                    if path.endswith(suffix))

    async def detail(self, run_id):
        self.web_request.query = {"run_id": run_id}
        return (await self.route("/detail")())["record"]

    async def test_quoted_upload_over_http_preserves_original_and_survives_restart(self):
        calls = []

        async def upstream(request):
            calls.append(await request.json())
            return web.json_response({"images": [{"image": base64.b64encode(harness.PNG).decode()}]}, status=201)

        app = web.Application()
        app.router.add_post("/ai/generate-image", upstream)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "GENERATE_URL", str(server.make_url("/ai/generate-image"))))
        self.main.generate_image = novelai.generate_image
        attachment = self.plugin.store.database.parent / "incoming.jpg"
        Image.new("RGB", (120, 60), "blue").save(attachment)
        original = attachment.read_bytes()
        event = harness.Event()
        event.components = [harness.Reply([harness.ChatImage(attachment)])]
        result = json.loads(await self.plugin.nai_edit(event, "black cat, red scarf"))

        self.assertTrue(result["sent_now"])
        self.assertEqual(len(calls), 1)
        request = calls[0]
        self.assertEqual((request["action"], request["input"]), ("img2img", "black cat, red scarf"))
        parameters = request["parameters"]
        wire_png = base64.b64decode(parameters["image"], validate=True)
        with Image.open(BytesIO(wire_png)) as decoded:
            self.assertEqual(decoded.format, "PNG")
            self.assertEqual(decoded.size, (parameters["width"], parameters["height"]))
            self.assertEqual(decoded.getpixel((decoded.width // 2, decoded.height // 2)), (0, 0, 254))
        self.assertEqual((parameters["strength"], parameters["noise"]), (0.55, 0.0))
        self.assertEqual(parameters["extra_noise_seed"], parameters["seed"])
        self.assertEqual(event.sent[0][0], harness.PNG)
        attachment.unlink()
        previous = json.loads(await self.plugin.nai_edit(event, "retry"))
        self.assertEqual(previous["run_id"], result["run_id"])
        await self.plugin.terminate()
        self.plugin = await self.load_instance()

        record = await self.detail(result["run_id"])
        source = record["source"]
        self.assertIsNone(source["parent_run_id"])
        self.assertEqual(source["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(source["message_id"], "original")
        self.assertEqual(record["payload"]["parameters"]["image"], source["asset_id"])
        self.assertNotIn(parameters["image"], json.dumps(record))
        path, opts = await self.route("/source")()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(opts["content_type"], "image/jpeg")
        self.web_request.username = "another-user"
        self.assertEqual((await self.route("/source")())[0], 403)
        self.assertEqual(len(calls), 1)

    async def test_follow_two_edits_back_to_a_pre_m2_generation(self):
        first = harness.Event(message_id="first")
        root = json.loads(await self.plugin.nai_generate(first, "a cat"))
        await self.plugin.terminate()
        # M1 has runs and assets but no source relation.
        with closing(sqlite3.connect(self.plugin.store.database)) as db:
            db.execute("DROP TABLE edit_sources")
        self.plugin = await self.load_instance()
        self.assertIsNone((await self.detail(root["run_id"]))["source"])
        for number in range(2):
            event = harness.Event(message_id=f"edit-{number}")
            # The original download URL is expired; the result caption resolves the local PNG.
            event.components = [harness.Reply([
                harness.ChatImage("missing"), harness.Plain(first.sent[0][1])
            ], sender_id="fixture-bot")]
            replies = [item async for item in self.plugin.edit_command(event, "cat with a green scarf")]
            self.assertEqual(replies, [])
            first = event
        child = self.plugin.store.list_recent()[0]
        parent = (await self.detail(child["run_id"]))["source"]
        self.assertEqual((await self.detail(parent["parent_run_id"]))["source"]["parent_run_id"], root["run_id"])
        self.assertEqual(self.upstream.await_count, 3)

    async def test_missing_ambiguous_foreign_or_invalid_image_never_submits(self):
        owner = harness.Event(message_id="gen")
        root = json.loads(await self.plugin.nai_generate(owner, "cat"))
        denied = harness.Event(origin="qq:group:elsewhere")
        denied.components = [harness.Reply([harness.Plain(owner.sent[0][1])], sender_id="fixture-bot")]
        unknown_reply = harness.Event()
        unknown_reply.components = [harness.Reply([])]
        multiple = harness.Event()
        multiple.components = [harness.Reply([harness.ChatImage("one"), harness.ChatImage("two")])]
        corrupt_file = self.plugin.store.database.parent / "broken.png"
        corrupt_file.write_bytes(b"not an image")
        corrupt = harness.Event()
        corrupt.components = [harness.ChatImage(corrupt_file)]
        for event in (denied, unknown_reply, multiple, corrupt):
            result = json.loads(await self.plugin.nai_edit(event, "add a scarf"))
            self.assertNotIn("run_id", result)
            self.assertFalse(event.sent)
        self.assertEqual(self.upstream.await_count, 1)
        self.assertEqual([row["run_id"] for row in self.plugin.store.list_recent()], [root["run_id"]])

    async def test_current_upload_can_reuse_its_source_id(self):
        attachment = self.plugin.store.database.parent / "upload.webp"
        Image.new("RGB", (30, 40), "green").save(attachment)
        event = harness.Event(message_id="attached")
        event.components = [harness.ChatImage(attachment)]
        first = json.loads(await self.plugin.nai_edit(event, "green coat"))
        source = (await self.detail(first["run_id"]))["source"]
        self.assertEqual(source["message_id"], "attached")
        attachment.unlink()
        retry = harness.Event(message_id="edit-again")
        retry.text = f"/nai_edit {source['asset_id']} gold coat"
        replies = [item async for item in self.plugin.edit_command(retry, retry.text.split(" ", 1)[1])]
        self.assertEqual(replies, [])
        latest = self.plugin.store.list_recent(1)[0]
        self.assertEqual(latest["payload"]["input"], "gold coat")
        self.assertEqual((await self.detail(latest["run_id"]))["source"]["sha256"], source["sha256"])
        retry.unified_msg_origin = "qq:group:other"
        self.assertNotIn("run_id", json.loads(await self.plugin.nai_edit(retry, "gold coat")))
        self.assertEqual(self.upstream.await_count, 2)

    async def test_known_bot_picture_without_caption_links_unique_matching_output(self):
        owner = harness.Event(message_id="first")
        root = json.loads(await self.plugin.nai_generate(owner, "cat"))
        path = self.plugin.store.image_path(root["run_id"])
        edit = harness.Event(message_id="next")
        edit.components = [harness.Reply([harness.ChatImage(path)], sender_id="fixture-bot")]
        child = json.loads(await self.plugin.nai_edit(edit, "with glasses"))
        self.assertEqual((await self.detail(child["run_id"]))["source"]["parent_run_id"], root["run_id"])
        # The upstream fixture returns identical PNGs; the next captionless reply is ambiguous.
        edit.message_obj.message_id = "ambiguous"
        self.assertNotIn("run_id", json.loads(await self.plugin.nai_edit(edit, "red glasses")))
        self.assertEqual(self.upstream.await_count, 2)

    async def test_explicit_asset_and_failed_upstream_keep_the_source(self):
        event = harness.Event(message_id="first")
        root = json.loads(await self.plugin.nai_generate(event, "cat"))
        event = harness.Event(message_id="second")
        event.text = f"/nai_edit {root['asset_id']} blue scarf"
        self.upstream.side_effect = novelai.GenerationError("timeout", uncertain=True)
        result = json.loads(await self.plugin.nai_edit(event, "blue scarf"))
        self.assertEqual(result["status"], "unknown")
        detail = await self.detail(result["run_id"])
        self.assertEqual(detail["source"]["asset_id"], root["asset_id"])
        self.assertEqual(detail["source"]["parent_run_id"], root["run_id"])
        self.assertIsNone(detail["asset_id"])
