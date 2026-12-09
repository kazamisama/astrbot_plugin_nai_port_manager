import base64
import json
import os
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

import novelai
from test_m1 import Event, PluginFixture, PNG


class RelayTests(PluginFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.calls = []
        self.accept_requests = False

        async def handle(request):
            self.calls.append((request.path, request.headers.get("Authorization"), await request.json()))
            if self.accept_requests and request.headers.get("Authorization") == "Bearer station-key":
                return web.json_response({"images": [{"image": base64.b64encode(PNG).decode("ascii")}]}, status=201)
            return web.json_response({"error": {"message": "Invalid station key."}}, status=401)

        app = web.Application()
        app.router.add_post("/nai/ai/{operation}", handle)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.base = str(server.make_url("/nai"))
        self.config["access"].update(relay_base_url=self.base + "/", relay_key="station-key")
        self.enterContext(patch.dict(os.environ, {"NOVELAI_API_TOKEN": "official-env-token"}))
        self.enterContext(patch.object(self.main, "generate_image", novelai.generate_image))

    async def test_command_uses_only_station_key_and_does_not_retry(self):
        plugin = await self.load_instance()
        event = Event()
        replies = [reply async for reply in plugin.draw_command(event, "a lighthouse")]
        self.assertIn("站内 Key 无效", replies[0])
        self.assertEqual(len(self.calls), 1)
        path, header, data = self.calls[0]
        self.assertEqual((path, header, data["input"]), ("/nai/ai/generate-image", "Bearer station-key", "a lighthouse"))
        run = plugin.store.get(replies[0].split("记录 ")[-1].rstrip("）"))
        self.assertEqual(run["status"], "failed")
        for secret in ("official-env-token", "fixture-token", "station-key"):
            self.assertNotIn(secret, json.dumps(run))

    async def test_director_and_upscale_preserve_relay_prefix(self):
        for render, args in ((novelai.extract_line_art, ()), (novelai.upscale_image, ((40, 40),))):
            with self.assertRaisesRegex(novelai.GenerationError, "站内 Key 无效"):
                await render("station-key", {"width": 40}, *args, base_url=self.base)
        self.assertEqual([path for path, _, _ in self.calls], ["/nai/ai/augment-image", "/nai/ai/upscale"])

    async def test_success_is_delivered_and_archived_through_relay(self):
        self.accept_requests = True
        plugin = await self.load_instance()
        event = Event()
        result = json.loads(await plugin.nai_generate(event, "a seaside station"))
        record = plugin.store.get(result["run_id"])
        self.assertEqual((record["status"], record["delivery"]), ("succeeded", "sent"))
        self.assertEqual(plugin.store.image_path(record["run_id"], record["asset_id"]).read_bytes(), PNG)
        self.assertEqual([image for image, _ in event.sent], [PNG])
        self.assertEqual(len(self.calls), 1)

    async def test_missing_station_key_does_not_use_official_token(self):
        self.config["access"]["relay_key"] = ""
        plugin = await self.load_instance()
        result = json.loads(await plugin.nai_generate(Event(), "a cat"))
        self.assertIn("尚未配置中转站内 Key", result["message"])
        self.assertNotIn("run_id", result)
        self.assertEqual(self.calls, [])

    async def test_bad_relay_configuration_stays_local(self):
        for base in ("", "/", "relative/nai", "http://8.8.8.8/nai", "https://a:b@example.org/nai",
                     "https://image.novelai.net", "https://example.org/nai?key=x"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                self.config["access"]["relay_base_url"] = base
                await self.load_instance()
