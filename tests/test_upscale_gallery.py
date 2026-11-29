import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

import novelai
import test_m1 as harness


def png(size):
    buffer = BytesIO()
    Image.new("RGB", size, "indigo").save(buffer, format="PNG")
    return buffer.getvalue()


class UpscaleGalleryTests(harness.PluginFixture):
    def route(self, suffix):
        return next(handler for path, handler, *_ in self.plugin.context.registered_web_apis
                    if path.endswith(suffix))

    async def test_record_cards_preserve_failed_rows_and_optional_thumbnails(self):
        record = json.loads(await self.plugin.nai_generate(harness.Event(), "渡轮停在左侧码头"))
        failed, _ = self.plugin.store.reserve("test", "qa", "failed", {"action": "sketch"})
        self.plugin.store.fail(failed["run_id"], "failed", "offline error")
        route = self.route("/runs")
        self.web_request.query = {"visuals": "1", "limit": "1"}
        first = await route()
        self.assertTrue(first["has_more"])
        self.assertEqual(first["items"][0]["status"], "failed")
        self.assertIsNone(first["items"][0]["thumbnail"])
        self.web_request.query["offset"] = "1"
        item = (await route())["items"][0]
        self.assertEqual((item["prompt"], item["action"]), ("渡轮停在左侧码头", "generate"))
        self.assertTrue(item["thumbnail"]["url"].startswith("data:image/webp;base64,"))
        self.assertNotIn("filename", item)
        self.plugin.store.image_path(record["run_id"]).unlink()
        self.assertIsNone((await route())["items"][0]["thumbnail"])
        del self.web_request.query["visuals"]
        self.assertNotIn("thumbnail", (await route())["items"][0])

    async def test_upscale_wire_dimensions_lineage_replay_and_gallery(self):
        self.config["generation"]["model"] = novelai.V5_MODEL
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        source = png((64, 96))
        self.upstream.return_value = source
        first = harness.Event(message_id="v5")
        original = json.loads(await self.plugin.nai_generate(first, "anime illustrator at a tram stop"))
        body = self.upstream.await_args.args[1]
        self.assertEqual((body["model"], body["parameters"]["params_version"]), (novelai.V5_MODEL, 4))

        calls = []
        output = png((128, 192))
        async def up(request):
            calls.append(await request.json())
            return web.json_response({"images": [{"image": base64.b64encode(output).decode()}]})
        server_app = web.Application()
        server_app.router.add_post("/ai/upscale", up)
        server = TestServer(server_app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "UPSCALE_URL", str(server.make_url("/ai/upscale"))))
        event = harness.Event(message_id="up")
        event.components = [harness.Reply([harness.Plain(first.sent[0][1])], sender_id="fixture-bot")]
        result = json.loads(await self.plugin.nai_upscale(event))
        self.assertTrue(result["sent_now"])
        self.assertEqual(event.sent[0][0], output)
        request, = calls
        self.assertEqual(set(request), {"image", "model", "declared_blur_sigma"})
        self.assertEqual(request["model"], novelai.V5_MODEL)
        with Image.open(BytesIO(base64.b64decode(request["image"]))) as submitted:
            self.assertEqual(submitted.size, (64, 96))
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        self.web_request.query = {"run_id": result["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        self.assertEqual(detail["source"]["parent_run_id"], original["run_id"])
        self.assertEqual(detail["payload"]["image"], original["asset_id"])
        g = detail["geometry"]
        self.assertEqual([g[k] for k in ("input_width", "input_height", "output_width", "output_height")],
                         [64, 96, 128, 192])
        again = json.loads(await self.plugin.nai_upscale(event))
        self.assertEqual(again["run_id"], result["run_id"])
        self.assertTrue(json.loads(await self.plugin.nai_image(event, result["asset_id"]))["sent_now"])
        self.assertEqual(len(calls), 1)
        self.web_request.query = {"kind": "upscale", "day": detail["created_at"][:10]}
        item, = (await self.route("/gallery/list")())["items"]
        self.assertEqual(item["asset_id"], result["asset_id"])
        self.assertEqual(item["thumbnail"]["height"], 192)
        self.web_request.query = {"asset_id": original["asset_id"]}
        preview = await self.route("/gallery/preview")()
        self.assertEqual(preview["derived"], [result["run_id"]])
        path, _ = await self.route("/gallery/download")()
        self.assertEqual(path.read_bytes(), source)
        self.web_request.username = "someone-else"
        for suffix in ("/gallery/list", "/gallery/preview", "/gallery/download"):
            self.assertEqual((await self.route(suffix)())[0], 403)

    async def test_invalid_upscale_source_and_bad_output_size(self):
        path = self.plugin.store.database.parent / "large.png"
        path.write_bytes(png((2048, 1600)))
        event = harness.Event()
        event.components = [harness.ChatImage(path)]
        with patch.object(self.main, "upscale_image", new=AsyncMock()) as upstream:
            self.assertNotIn("run_id", json.loads(await self.plugin.nai_upscale(event)))
            self.assertEqual(self.plugin.store.list_recent(), [])
            upstream.assert_not_awaited()
        with patch.object(novelai, "_post_image", new=AsyncMock(return_value=png((40, 20)))):
            with self.assertRaises(novelai.GenerationError) as failed:
                await novelai.upscale_image("test", {}, (40, 20))
            self.assertTrue(failed.exception.uncertain)

    async def test_gallery_includes_uploaded_original_and_mask_once_and_pages_old_outputs(self):
        folder = self.plugin.store.database.parent
        source = folder / "source.png"
        mask = folder / "mask.png"
        source.write_bytes(png((64, 96)))
        selection = Image.new("L", (64, 96))
        selection.paste(255, (16, 16, 48, 48))
        selection.save(mask)
        self.upstream.return_value = png((832, 1216))
        for index in range(2):
            event = harness.Event(message_id=f"masked-{index}")
            event.components = [harness.Reply([harness.ChatImage(source)]), harness.ChatImage(mask)]
            self.assertTrue(json.loads(await self.plugin.nai_inpaint(event, "stars"))["sent_now"])
        for kind, count in (("mask", 1), ("source", 1), ("infill", 2), ("generate", 0)):
            self.web_request.query = {"kind": kind}
            rows = (await self.route("/gallery/list")())["items"]
            self.assertEqual(len(rows), count)
        for index in range(13):
            row, _ = self.plugin.store.reserve("origin", "sender", str(index), {"action": "generate"})
            self.plugin.store.complete(row["run_id"], harness.PNG)
        self.web_request.query = {"kind":"generate"}
        page = await self.route("/gallery/list")()
        self.assertEqual(len(page["items"]), 12)
        self.assertTrue(page["has_more"])
        self.web_request.query["offset"] = "12"
        last = await self.route("/gallery/list")()
        self.assertFalse(last["has_more"])
        self.assertEqual(len(last["items"]), 1)
