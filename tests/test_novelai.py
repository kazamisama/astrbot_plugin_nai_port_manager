import base64
import unittest
from io import BytesIO
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

import novelai


class NovelAIProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = 0
        self.payload = novelai.build_payload("a cat", "blurry", novelai.MODEL, 832, 1216, 23, 17)
        self.token = "local-test-token"
        output = BytesIO()
        Image.new("RGB", (2, 2), "red").save(output, "PNG")
        self.png = output.getvalue()

    async def serve(self, handler):
        async def counted(request):
            self.calls += 1
            return await handler(request)

        app = web.Application()
        app.router.add_post("/ai/generate-image", counted)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "GENERATE_URL", str(server.make_url("/ai/generate-image"))))

    async def test_post_v45_and_preserve_original_png(self):
        captured = {}

        async def handle(request):
            captured["headers"] = request.headers
            captured["payload"] = await request.json()
            encoded = base64.b64encode(self.png).decode("ascii")
            return web.json_response({"images": [{"image": encoded, "index": 0, "seed": 17}]}, status=201)

        await self.serve(handle)
        result = await novelai.generate_image(self.token, self.payload)
        self.assertEqual(result, self.png)
        self.assertEqual(self.calls, 1)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer " + self.token)
        self.assertEqual(captured["headers"]["Accept"], "application/json")
        request = captured["payload"]
        self.assertEqual(request["action"], "generate")
        self.assertEqual(request["model"], "nai-diffusion-4-5-full")
        self.assertEqual(request["input"], "a cat")
        params = request["parameters"]
        self.assertEqual((params["width"], params["height"], params["steps"], params["seed"]), (832, 1216, 23, 17))
        self.assertEqual(params["n_samples"], 1)
        self.assertEqual(params["image_format"], "png")
        self.assertEqual(params["v4_prompt"]["caption"]["base_caption"], "a cat")
        self.assertEqual(params["v4_negative_prompt"]["caption"]["base_caption"], "blurry")
        self.assertNotIn(self.token, str(request))

    async def test_http_errors_are_sanitized_and_never_retried(self):
        status = 401

        async def handle(request):
            return web.Response(text=self.token, status=status)

        await self.serve(handle)
        for status, uncertain in ((401, False), (402, False), (429, False), (504, True)):
            with self.subTest(status=status):
                calls = self.calls
                with self.assertRaises(novelai.GenerationError) as raised:
                    await novelai.generate_image(self.token, self.payload)
                self.assertEqual(raised.exception.uncertain, uncertain)
                self.assertNotIn(self.token, str(raised.exception))
                self.assertIn(str(status), str(raised.exception))
                self.assertEqual(self.calls, calls + 1)

    async def test_invalid_success_responses_do_not_become_assets(self):
        images = []

        async def handle(request):
            return web.json_response({"images": images}, status=201)

        png = {"image": base64.b64encode(self.png).decode("ascii")}
        truncated = {"image": base64.b64encode(self.png[:-1]).decode("ascii")}
        await self.serve(handle)
        for images in ([], [png, png], [{"image": "invalid base64"}], [truncated]):
            with self.subTest(images=images):
                with self.assertRaises(novelai.GenerationError) as raised:
                    await novelai.generate_image(self.token, self.payload)
                self.assertTrue(raised.exception.uncertain)
        self.assertEqual(self.calls, 4)

    async def test_disconnected_after_submission_is_uncertain(self):
        async def disconnect(request):
            await request.read()
            request.transport.close()
            return web.Response()

        await self.serve(disconnect)
        with self.assertRaises(novelai.GenerationError) as raised:
            await novelai.generate_image(self.token, self.payload)
        self.assertTrue(raised.exception.uncertain)
        self.assertEqual(self.calls, 1)
