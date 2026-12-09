"""M1 command and tool integration tests with a temporary plugin data directory."""

import asyncio
import base64
import importlib
import json
import logging
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import novelai
import shaft_preview
import storage


ROOT = Path(__file__).resolve().parents[1]
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg"
    "YGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


class ChatImage:
    def __init__(self, path):
        self.path = path

    async def convert_to_file_path(self):
        return str(self.path)


class File:
    def __init__(self, path):
        self.path = path

    async def get_file(self):
        return str(self.path)


class Plain:
    def __init__(self, text):
        self.text = text


class Reply:
    def __init__(self, chain, sender_id="100", id="original"):
        self.chain = chain
        self.sender_id = sender_id
        self.id = id
        self.message_str = ""


class Event:
    def __init__(self, message_id="42", origin="qq:group:cats", sender="100", platform="qq"):
        self.message_obj = types.SimpleNamespace(message_id=message_id)
        self.unified_msg_origin = origin
        self.sender = sender
        self.platform = platform
        self.sent = []
        self.fail_send = False
        self.components = []
        self.text = ""

    def get_messages(self):
        return self.components

    def get_message_str(self):
        return self.text

    def get_platform_name(self):
        return self.platform

    def get_self_id(self):
        return "fixture-bot"

    def get_sender_id(self):
        return self.sender

    def get_platform_id(self):
        return self.platform

    def plain_result(self, text):
        return text

    def image_result(self, path):
        return types.SimpleNamespace(message=lambda caption: (Path(path), caption))

    async def send(self, result):
        if self.fail_send:
            raise ConnectionError("test platform disconnected")
        path, caption = result
        self.sent.append((path.read_bytes(), caption))


class Star:
    def __init__(self, context):
        self.context = context
        self.logger = logging.getLogger("tests.nai.m1")


def load_plugin(data_dir, web_request):
    """Keep fake framework modules local to this import, including under full discovery."""
    package = "_nai_m1_test_plugin"

    def module(name, **exports):
        result = types.ModuleType(name)
        result.__dict__.update(exports)
        return result

    def identity_decorator(*args, **kwargs):
        return lambda function: function

    framework = types.SimpleNamespace(command=identity_decorator, llm_tool=identity_decorator, regex=identity_decorator)
    modules = {
        package: module(package, __path__=[str(ROOT)]),
        f"{package}.storage": storage,
        f"{package}.novelai": novelai,
        f"{package}.shaft_preview": shaft_preview,
        "astrbot": module("astrbot", __path__=[]),
        "astrbot.api": module("astrbot.api", __path__=[], AstrBotConfig=dict),
        "astrbot.api.event": module("astrbot.api.event", AstrMessageEvent=Event, filter=framework),
        "astrbot.api.star": module(
            "astrbot.api.star", Star=Star, Context=object,
            StarTools=types.SimpleNamespace(get_data_dir=lambda: data_dir),
        ),
        "astrbot.api.message_components": module(
            "astrbot.api.message_components", Image=ChatImage, Plain=Plain, Reply=Reply, File=File,
        ),
        "astrbot.api.web": module(
            "astrbot.api.web", error_response=lambda message, status_code=400: (status_code, message),
            file_response=lambda path, **kwargs: (path, kwargs), json_response=lambda data: data,
            request=web_request,
        ),
        "astrbot.core": module("astrbot.core", __path__=[]),
        "astrbot.core.workspace": module("astrbot.core.workspace", API_KEY_USERNAME_PREFIX="apikey:"),
        "astrbot.core.cron": module("astrbot.core.cron", __path__=[]),
        "astrbot.core.cron.events": module("astrbot.core.cron.events", CronMessageEvent=type("CronEvent", (Event,), {})),
        "astrbot.core.star": module("astrbot.core.star", __path__=[]),
        "astrbot.core.star.filter": module("astrbot.core.star.filter", __path__=[]),
        "astrbot.core.star.filter.command": module("astrbot.core.star.filter.command", GreedyStr=str),
    }
    with patch.dict(sys.modules, modules):
        return importlib.import_module(f"{package}.main")


class PluginFixture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.web_request = types.SimpleNamespace(username="fixture-admin", query={})
        self.main = load_plugin(Path(temp_dir.name), self.web_request)
        schema = json.loads((ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
        self.config = {
            group: {key: item["default"] for key, item in settings["items"].items()}
            for group, settings in schema.items()
        }
        self.enterContext(patch.dict(os.environ, {"NOVELAI_API_TOKEN": ""}))
        self.config["access"].update(
            owner_identity="qq:100", api_token="fixture-token", dashboard_username="fixture-admin"
        )
        self.upstream = AsyncMock(return_value=PNG)
        self.enterContext(patch.object(self.main, "generate_image", new=self.upstream))
        self.plugin = await self.load_instance()

    async def load_instance(self):
        context = types.SimpleNamespace(registered_web_apis=[])
        context.register_web_api = lambda *route: context.registered_web_apis.append(route)
        plugin = self.main.NovelAIImagePlugin(context, self.config)
        await plugin.initialize()
        self.addAsyncCleanup(plugin.terminate)
        return plugin


class M1IntegrationTests(PluginFixture):
    async def test_one_request_from_command_and_tool_uses_actual_schema_defaults(self):
        event = Event()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def generate(*args, **kwargs):
            entered.set()
            await release.wait()
            return PNG

        self.upstream.side_effect = generate

        async def command():
            return [reply async for reply in self.plugin.draw_command(event, "  watercolor cat  ")]

        started = asyncio.create_task(command())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            duplicate = json.loads(await self.plugin.nai_generate(event, "a different prompt"))
            self.assertEqual(duplicate["status"], "pending")
        finally:
            release.set()
            replies = await asyncio.wait_for(started, 5)

        self.assertEqual(replies, [])
        self.upstream.assert_awaited_once()
        run_id = duplicate["run_id"]
        record = self.plugin.store.get(run_id)
        token, request = self.upstream.await_args.args
        self.assertEqual(token, "fixture-token")
        self.assertEqual(record["payload"], request)
        self.assertNotIn(token, json.dumps(record))
        self.assertEqual(request["input"], "watercolor cat")
        parameters = request["parameters"]
        self.assertEqual(f"{parameters['width']}x{parameters['height']}", self.config["generation"]["size"])
        self.assertEqual(parameters["steps"], self.config["generation"]["steps"])
        self.assertEqual(parameters["negative_prompt"], self.config["generation"]["negative_prompt"])
        self.assertTrue(0 <= parameters["seed"] < 2**32)
        self.assertEqual((record["status"], record["delivery"]), ("succeeded", "sent"))
        self.assertEqual([image for image, _ in event.sent], [PNG])
        self.assertIn(record["asset_id"], event.sent[0][1])
        self.assertIn(run_id, event.sent[0][1])
        self.web_request.query = {"run_id": run_id}
        detail = next(handler for path, handler, *_ in self.plugin.context.registered_web_apis
                      if path.endswith("/detail"))
        dashboard = (await detail())["record"]
        self.assertEqual(dashboard["payload"], request)
        self.assertEqual((dashboard["run_id"], dashboard["sha256"]), (run_id, record["sha256"]))

    async def test_dashboard_inherits_current_admin_and_respects_override(self):
        self.config["access"]["dashboard_username"] = ""
        inherited = await self.load_instance()
        dashboard = {"username": "instance-admin"}
        inherited.context.get_config = lambda: {"dashboard": dashboard}

        def runs(plugin):
            return next(handler for path, handler, *_ in plugin.context.registered_web_apis
                        if path.endswith("/runs"))

        default_route, explicit_route = runs(inherited), runs(self.plugin)
        self.web_request.username = "instance-admin"
        self.assertEqual((await default_route())["items"], [])
        self.assertEqual((await explicit_route())[0], 403)
        dashboard["username"] = "renamed-admin"
        self.assertEqual((await default_route())[0], 403)
        self.web_request.username = "renamed-admin"
        self.assertEqual((await default_route())["items"], [])
        self.web_request.username = "fixture-admin"
        self.assertEqual((await explicit_route())["items"], [])
        self.assertEqual((await default_route())[0], 403)
        for username in ("", "apikey:fixture", "someone-else"):
            self.web_request.username = username
            self.assertEqual((await default_route())[0], 403)
            self.assertEqual((await explicit_route())[0], 403)

    async def test_user_platform_and_source_scope_are_enforced(self):
        for event in (Event(sender="101"), Event(platform="other"), self.main.CronMessageEvent()):
            denied = json.loads(await self.plugin.nai_generate(event, "cat"))
            self.assertNotIn("run_id", denied)
        self.upstream.assert_not_awaited()
        self.assertEqual(self.plugin.store.list_recent(), [])

        owner = Event()
        row = json.loads(await self.plugin.nai_generate(owner, "cat"))
        for event in (Event(sender="101"), Event(platform="other"), Event(origin="qq:group:elsewhere")):
            response = json.loads(await self.plugin.nai_image(event, row["asset_id"]))
            self.assertNotIn("run_id", response)
            self.assertEqual(event.sent, [])
        self.upstream.assert_awaited_once()

    async def test_failed_delivery_can_resend_after_reload_without_another_generation(self):
        initial = Event()
        initial.fail_send = True
        with self.assertLogs("tests.nai.m1", level="WARNING"):
            saved = json.loads(await self.plugin.nai_generate(initial, "cat"))
        self.assertEqual((saved["status"], saved["delivery"]), ("succeeded", "failed"))
        await self.plugin.terminate()
        reloaded = await self.load_instance()

        outgoing = Event(message_id="next")
        replies = [reply async for reply in reloaded.resend_command(outgoing, saved["asset_id"])]
        self.assertEqual(replies, [])
        self.assertEqual([image for image, _ in outgoing.sent], [PNG])
        record = reloaded.store.get(saved["run_id"])
        self.assertEqual(record["delivery"], "sent")
        result = json.loads(await reloaded.nai_image(outgoing, saved["run_id"]))
        self.assertTrue(result["sent_now"])
        self.assertEqual(len(reloaded.store.list_recent()), 1)
        self.upstream.assert_awaited_once()

    async def test_uncertain_result_never_reissues_charge_for_same_message(self):
        event = Event()
        self.upstream.side_effect = novelai.GenerationError("response interrupted", uncertain=True)
        first = json.loads(await self.plugin.nai_generate(event, "cat"))
        self.assertEqual(first["status"], "unknown")
        self.assertIsNone(self.plugin.store.get(first["run_id"])["asset_id"])
        self.assertEqual(event.sent, [])
        await self.plugin.terminate()
        reloaded = await self.load_instance()
        repeat = json.loads(await reloaded.nai_generate(event, "cat again"))
        self.assertEqual((repeat["run_id"], repeat["status"]), (first["run_id"], "unknown"))
        replies = [reply async for reply in reloaded.resend_command(event, first["run_id"])]
        self.assertEqual(len(replies), 1)
        self.assertEqual(event.sent, [])
        self.upstream.assert_awaited_once()

    async def test_missing_owner_token_or_message_id_creates_no_record(self):
        event = Event()
        self.config["access"]["owner_identity"] = ""
        unbound = await self.load_instance()
        guidance = json.loads(await unbound.nai_generate(event, "cat"))
        self.assertIn("qq:100", guidance["message"])
        self.config["access"].update(owner_identity="qq:100", api_token="")
        no_token = await self.load_instance()
        response = json.loads(await no_token.nai_generate(event, "cat"))
        self.assertIn("Token", response["message"])
        missing_id = json.loads(await self.plugin.nai_generate(Event(message_id=None), "cat"))
        self.assertNotIn("run_id", missing_id)
        self.assertEqual(self.plugin.store.list_recent(), [])
        self.upstream.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
