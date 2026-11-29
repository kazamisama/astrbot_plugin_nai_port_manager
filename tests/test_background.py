import base64
import hashlib
import json
import sqlite3
import zipfile
from contextlib import closing
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

import novelai
import test_m1 as harness


def cutout(color, size, transparent=True):
    image = Image.new("RGBA", size, (*color, 255))
    if transparent:
        image.paste((0, 0, 0, 0), (0, 0, size[0] // 2, size[1]))
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def zipped(entries):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buffer.getvalue()


class BackgroundTests(harness.PluginFixture):
    def route(self, suffix):
        return next(fn for path, fn, *_ in self.plugin.context.registered_web_apis if path.endswith(suffix))

    async def test_reply_zip_three_assets_resend_and_source_after_restart(self):
        size = (832, 1216)
        self.upstream.return_value = cutout((200, 110, 50), size, False)
        initial = harness.Event(message_id="original")
        parent = json.loads(await self.plugin.nai_generate(initial, "rainy tram stop"))
        native = initial.sent[0][0]
        images = {role: cutout(color, size) for role, color in
                  zip(novelai.CUTOUT_ROLES, ((20, 10, 40), (120, 70, 55), (200, 130, 80)))}
        calls = []

        async def handle(request):
            self.assertEqual(request.headers["Accept"], "application/zip")
            calls.append(await request.json())
            return web.Response(body=zipped([(role + ".png", images[role])
                                for role in ("blend", "masked", "generated")]), content_type="application/zip")

        app = web.Application()
        app.router.add_post("/ai/augment-image", handle)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.enterContext(patch.object(novelai, "AUGMENT_URL", str(server.make_url("/ai/augment-image"))))
        event = harness.Event(message_id="remove")
        event.components = [harness.Reply([harness.Plain(initial.sent[0][1])], sender_id="fixture-bot")]
        result = json.loads(await self.plugin.nai_remove_background(event))
        self.assertTrue(result["sent_now"])
        self.assertEqual(event.sent[0][0], images["masked"])
        wire, = calls
        self.assertEqual((wire["req_type"], wire["width"], wire["height"]), ("bg-removal", *size))
        with Image.open(BytesIO(base64.b64decode(wire["image"]))) as submitted:
            self.assertEqual(submitted.size, size)
        await self.plugin.terminate()
        self.plugin = await self.load_instance()
        again = json.loads(await self.plugin.nai_remove_background(event))
        self.assertEqual(again["run_id"], result["run_id"])
        self.web_request.query = {"run_id": result["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
        self.assertEqual(detail["payload"]["image"], parent["asset_id"])
        self.assertEqual(detail["source"]["sha256"], hashlib.sha256(native).hexdigest())
        source_path, _ = await self.route("/runs/source")()
        self.assertEqual(source_path.read_bytes(), native)
        self.assertEqual([r["role"] for r in detail["outputs"]], list(novelai.CUTOUT_ROLES))
        self.assertEqual(len({row["asset_id"] for row in detail["outputs"]}), 3)
        for output in detail["outputs"]:
            identifier = output["asset_id"]
            self.web_request.query = {"asset_id": identifier}
            path, _ = await self.route("/gallery/download")()
            self.assertEqual(path.read_bytes(), images[output["role"]])
            await self.plugin.nai_image(event, identifier)
            self.assertEqual(event.sent[-1][0], images[output["role"]])
        self.web_request.query = {"kind": "bg-removal"}
        rows = (await self.route("/gallery/list")())["items"]
        self.assertEqual({row["variant"] for row in rows}, set(novelai.CUTOUT_ROLES))
        # Reuse the selected alternate, even when the caption also names the primary run.
        edit = harness.Event(message_id="variant-edit")
        edit.components = [harness.Reply([harness.Plain(event.sent[-1][1])], sender_id="fixture-bot")]
        derived = json.loads(await self.plugin.nai_edit(edit, "night sky"))
        self.assertTrue(derived["sent_now"])
        self.assertEqual(self.plugin.store.get_source(derived["run_id"])["sha256"],
                         hashlib.sha256(images["blend"]).hexdigest())
        self.assertEqual(len(calls), 1)

    async def test_literal_reply_shortcut_delivers_once_and_leaves_other_senders_alone(self):
        source = self.plugin.store.database.parent / "station.png"
        source.write_bytes(cutout((42, 20, 30), (832, 1216), False))
        outputs = {role: cutout((idx, 40, 60), (832, 1216))
                   for idx, role in enumerate(novelai.CUTOUT_ROLES)}
        event = harness.Event(message_id="literal")
        event.components = [harness.Reply([harness.ChatImage(source)])]
        event.text = "去掉背景"
        event.stop_event = Mock()
        with patch.object(self.main, "remove_background", new=AsyncMock(return_value=outputs.copy())) as post:
            await self.plugin.remove_background_reply(event)
            self.assertEqual(event.sent[0][0], outputs["masked"])
            event.stop_event.assert_called_once()
            duplicate = json.loads(await self.plugin.nai_remove_background(event))
            self.assertEqual(duplicate["status"], "succeeded")
            other = harness.Event(sender="stranger")
            other.components = event.components
            other.stop_event = Mock()
            await self.plugin.remove_background_reply(other)
            other.stop_event.assert_not_called()
            self.assertFalse(other.sent)
            post.assert_awaited_once()

    async def test_keep_person_and_umbrella_routes_to_v5_and_traces_original(self):
        size = (832, 1216)
        native = cutout((201, 145, 85), size, False)
        self.upstream.return_value = native
        original = harness.Event(message_id="umbrella-original")
        parent = json.loads(await self.plugin.nai_generate(original, "person and umbrella at tram stop"))
        self.upstream.reset_mock()
        self.upstream.return_value = cutout((201, 145, 85), size)
        event = harness.Event(message_id="keep-person-and-umbrella")
        event.text = "去掉背景，保留人物和伞"
        event.components = [harness.Reply([harness.Plain(original.sent[0][1])], sender_id="fixture-bot")]
        event.stop_event = Mock()
        await self.plugin.remove_background_reply(event)
        event.stop_event.assert_called_once()
        self.assertEqual(event.sent[0][0], self.upstream.return_value)
        wire = self.upstream.await_args.args[1]
        self.assertEqual((wire["action"], wire["model"]), ("img2img", novelai.V5_MODEL))
        params = wire["parameters"]
        self.assertTrue(params["straight_alpha"] and params["tag_hint_transparent_background"])
        self.assertIn("umbrella", wire["input"])
        with Image.open(BytesIO(base64.b64decode(params["image"]))) as im:
            self.assertEqual(im.getpixel((0, 0)), (201, 145, 85, 255))
        repeat = json.loads(await self.plugin.nai_remove_background(event, "person and umbrella"))
        self.upstream.assert_awaited_once()
        self.web_request.query = {"run_id": repeat["run_id"]}
        detail = (await self.route("/runs/detail")())["record"]
        self.assertEqual(detail["payload"]["parameters"]["image"], parent["asset_id"])
        self.assertEqual(detail["source"]["parent_run_id"], parent["run_id"])
        path, _ = await self.route("/runs/source")()
        self.assertEqual(path.read_bytes(), native)

    async def test_replied_original_reuses_matching_masked_result_and_protects_pixels(self):
        size = (832, 1216)
        path = self.plugin.store.images.parent / "umbrella.png"
        original = cutout((95, 35, 16), size, False)
        path.write_bytes(original)
        components = [harness.Reply([harness.ChatImage(path)])]
        prior = harness.Event(message_id="native-cutout")
        prior.components = components
        native = cutout((95, 35, 16), size)
        with patch.object(self.main, "remove_background", new=AsyncMock(
            return_value={role: native for role in novelai.CUTOUT_ROLES}
        )) as director:
            prev = json.loads(await self.plugin.nai_remove_background(prior))
        director.assert_awaited_once()
        drawable = Image.new("RGBA", size)
        drawable.paste((99, 83, 20, 230), (230, 50, 247, 780))
        drawable.paste((1, 2, 3, 255), (500, 100, 720, 860))
        buf = BytesIO()
        drawable.save(buf, "PNG")
        self.upstream.return_value = buf.getvalue()
        event = harness.Event(message_id="protected-umbrella")
        event.components, event.text, event.stop_event = components, "去掉背景，保留人物和伞", Mock()
        await self.plugin.remove_background_reply(event)
        event.stop_event.assert_called_once()
        self.upstream.assert_awaited_once()
        params = self.upstream.await_args.args[1]
        self.assertNotIn("protected_cutout", params)
        with Image.open(BytesIO(base64.b64decode(params["parameters"]["image"]))) as guide:
            self.assertEqual(guide.getpixel((0, 0))[3], 0)
            self.assertEqual(guide.getpixel((550, 150)), (95, 35, 16, 255))
        with Image.open(BytesIO(event.sent[0][0])) as final:
            self.assertEqual(final.getpixel((550, 150)), (95, 35, 16, 255))
            self.assertEqual(final.getpixel((240, 200)), (99, 83, 20, 230))
        row = self.plugin.store.get_for_message(event.unified_msg_origin, event.get_sender_id(), event.message_obj.message_id)
        self.assertEqual(row["payload"]["protected_cutout"]["run_id"], prev["run_id"])
        self.assertIsNone(self.plugin.store.find_masked_cutout(hashlib.sha256(original).hexdigest(), "other", "100"))
        self.assertIsNone(self.plugin.store.find_masked_cutout(hashlib.sha256(original).hexdigest(), event.unified_msg_origin, "other"))
        self.web_request.query = {"run_id": row["run_id"]}
        src, _ = await self.route("/runs/source")()
        self.assertEqual(src.read_bytes(), original)
        with self.assertRaisesRegex(novelai.GenerationError, "新前景"):
            novelai.finish_cutout(native, size, (0, 0, *size), size, native)

    async def test_v5_rejects_opaque_result_without_charging_again(self):
        source = self.plugin.store.images.parent / "opaque.png"
        source.write_bytes(cutout((16, 20, 24), (832, 1216), False))
        self.upstream.return_value = source.read_bytes()
        event = harness.Event(message_id="opaque-cutout")
        event.components = [harness.Reply([harness.ChatImage(source)])]
        failed = json.loads(await self.plugin.nai_remove_background(event, "person and umbrella"))
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(self.plugin.store.get(failed["run_id"])["asset_id"])
        self.assertFalse(event.sent)
        self.assertEqual(self.plugin.store.get_source(failed["run_id"])["sha256"],
                         hashlib.sha256(source.read_bytes()).hexdigest())
        again = json.loads(await self.plugin.nai_remove_background(event, "person and umbrella"))
        self.assertEqual(again["run_id"], failed["run_id"])
        self.upstream.assert_awaited_once()

    def test_v5_checks_transparency_inside_original_frame(self):
        raw = cutout((30, 40, 60), (16, 8))
        with self.assertRaisesRegex(novelai.GenerationError, "透明前景"):
            novelai.finish_cutout(raw, (16, 8), (8, 0, 16, 8), (6, 6))
        almost_opaque = Image.new("RGBA", (100, 100), "red")
        almost_opaque.paste((0, 0, 0, 0), (0, 0, 1, 100))
        stream = BytesIO()
        almost_opaque.save(stream, "PNG")
        with self.assertRaisesRegex(novelai.GenerationError, "已拦下回图"):
            novelai.finish_cutout(stream.getvalue(), (100, 100), (0, 0, 100, 100), (100, 100))
        resized = novelai.finish_cutout(raw, (16, 8), (2, 0, 14, 8), (24, 16))
        with Image.open(BytesIO(resized)) as im:
            self.assertEqual(im.size, (24, 16))
            self.assertEqual(im.getchannel("A").getextrema(), (0, 255))
        with self.assertRaisesRegex(novelai.GenerationError, "尺寸"):
            novelai.finish_cutout(raw, (8, 8), (0, 0, 8, 8), (8, 8))

    async def test_invalid_and_foreign_input_does_not_send(self):
        with patch.object(self.main, "remove_background", new=AsyncMock()) as post:
            for event in (harness.Event(), harness.Event(sender="other")):
                self.assertNotIn("run_id", json.loads(await self.plugin.nai_remove_background(event)))
            self.assertEqual(self.plugin.store.list_recent(), [])
            post.assert_not_awaited()

    def test_numeric_archive_order_and_invalid_cutouts(self):
        size = (8, 12)
        raws = [cutout((c, 11, 12), size) for c in (10, 20, 30)]
        files = [(f"image_{i}.png", raws[i]) for i in (2, 0, 1)]
        self.assertEqual(list(novelai._decode_cutouts(zipped(files), size, size).values()), raws)
        resized = novelai._decode_cutouts(zipped(files), size, (4, 6))["masked"]
        with Image.open(BytesIO(resized)) as im:
            self.assertEqual(im.size, (4, 6))
        for body in (b"not a zip", zipped(files[:2]), zipped([("image_0.png", cutout((0,0,0), size, False)),
                     ("image_1.png",raws[1]), ("image_2.png",raws[2])])):
            with self.assertRaises(novelai.GenerationError) as caught:
                novelai._decode_cutouts(body, size, size)
            self.assertTrue(caught.exception.uncertain)

    def test_variants_become_visible_together_after_recovery(self):
        store = self.plugin.store
        record, _ = store.reserve("chat", "owner", "crash", {"action":"bg-removal"})
        key = record["run_id"]
        with closing(sqlite3.connect(store.database)) as db:
            db.execute("CREATE TRIGGER stop_index BEFORE INSERT ON assets BEGIN SELECT RAISE(ABORT, 'test'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            store.complete(key, harness.PNG, variants={"blend":harness.PNG, "generated":harness.PNG})
        self.assertEqual(store.outputs(key), [])
        with closing(sqlite3.connect(store.database)) as db:
            db.execute("DROP TRIGGER stop_index")
        recovered = type(store)(store.database.parent)
        self.assertEqual(recovered.get(key)["status"], "succeeded")
        self.assertEqual(len(recovered.outputs(key)), 3)
