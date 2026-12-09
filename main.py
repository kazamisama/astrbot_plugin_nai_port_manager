import asyncio
import json
import os
import re
import secrets
import sqlite3

from astrbot.api import AstrBotConfig
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Reply
from astrbot.api.star import Context, Star, StarTools
from astrbot.core.cron.events import CronMessageEvent
from astrbot.core.star.filter.command import GreedyStr

from .dashboard import register_dashboard
from .edit_image import IMAGE_ID, finish_inpaint, prepare_protected_cutout, read_protected_cutout, resolve_edit_inputs, resolve_reference_pair, resolve_reroll_parent, resolve_source
from .novelai import (
    DIRECTOR_OPERATIONS, INPAINT_MODEL, MODEL, V5_MODEL, GenerationError, build_payload, build_reference_payload,
    change_emotion, colorize_image, emotion_parameters, extract_line_art, finish_cutout, generate_image,
    declutter_image, relay_base_url, remove_background, sketch_image, upscale_image,
)
from .reroll import prepare_variation
from .shaft_preview import shaft_preview_png
from .storage import RecordStore
from .templates import TemplateLibrary, public_version


REMOVE_BG_REPLY = re.compile(r"^去掉背景(?:[，,、\s]*保留(?P<umbrella>人物和伞))?[。！!]?\Z")
EMOTION_REPLY = re.compile(r"^把表情改成\s*(?P<expression>[a-zA-Z\u3400-\u9fff]+)[。！!]?\Z")
STYLE_REPLY = re.compile(r"^参考这张图的画风[，,：:\s]*(?P<prompt>[\s\S]*)\Z")
CHARACTER_REPLY = re.compile(r"^参考这个角色[，,：:\s]*(?P<prompt>[\s\S]*)\Z")
DUAL_REPLY = re.compile(r"^角色看回复图[，,、\s]+画风看附图[，,：:\s]*(?P<prompt>[\s\S]*)\Z")
REPROMPT_REPLY = re.compile(r"^只改提示词(?:[：:，,\s]+(?P<prompt>[\s\S]*))?\Z")
TEMPLATE_SCENE = re.compile(r"^用(?P<name>[^\r\n]{1,80}?)模板[，,]\s*(?:画一张|画)?(?P<scene>[\s\S]*)\Z")
PERSON_AND_UMBRELLA = (
    "the same person holding the same open umbrella, hands gripping its shaft, "
    "preserve the canopy material, ribs, shaft, handle and items carried by the person"
)


def reference_request(prompt, binding, operation):
    style_strength = None
    if binding is None:
        parts = re.split(r"(?:^|\s+)--(seed|strength|style-strength|same-outfit)(?=\s|$)", prompt)
        prompt = parts[0].strip()
        options = dict(zip(parts[1::2], parts[2::2]))
        same_outfit = "same-outfit" in options
        if same_outfit and (operation not in ("character", "dual") or options["same-outfit"].strip()):
            raise ValueError("--same-outfit 是角色参考的无值开关，请放在画面描述之后。")
        if "style-strength" in options and operation != "dual":
            raise ValueError("--style-strength 用于单独指定双图参考中的画风强度。")
        try:
            if operation == "dual":
                style_strength = float(options.get("style-strength", 1.0))
            strength = float(options.get("strength", 1.0))
            seed = int(options.get("seed", -1))
        except ValueError:
            raise ValueError("参数示例：--strength 1.0 --seed 3647824445。") from None
    elif operation == "dual":
        strength, seed, same_outfit, style_strength = binding
    else:
        strength, seed, same_outfit = binding
    if operation == "dual" and (type(style_strength) not in (int, float) or not 0 <= style_strength <= 5):
        raise ValueError("画风参考强度须为 0 到 5。")
    if type(same_outfit) is not bool:
        raise ValueError("是否优先保留同款服装须为布尔值。")
    if not prompt.strip(" \t\r\n。！？!?,，"):
        raise ValueError("请在参考图后面描述新画面。")
    if type(strength) not in (float, int) or not 0 <= strength <= 5:
        raise ValueError("参考强度须为 0 到 5。")
    if type(seed) is not int or not -1 <= seed < 2**32:
        raise ValueError("种子须为 0 至 4294967295 的整数，-1 表示随机。")
    description = "style" if operation == "style" else "character"
    if same_outfit:
        description = "character_mainoutfit"
    return prompt, float(strength), secrets.randbits(32) if seed == -1 else seed, description, style_strength


class NovelAIImagePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        access = config["access"]
        defaults = config["generation"]
        self.owner = access["owner_identity"].strip()
        self.dashboard_user = access["dashboard_username"].strip()
        self.base_url = relay_base_url(access.get("relay_base_url", ""))
        station_key = access.get("relay_key", "").strip()
        if station_key and not self.base_url:
            raise ValueError("填写站内 Key 时也需要填写中转地址。")
        if self.base_url:
            self.token = station_key
        else:
            self.token = (os.environ.get("NOVELAI_API_TOKEN") or access["api_token"]).strip()
        sizes = {"832x1216": (832, 1216), "1216x832": (1216, 832), "1024x1024": (1024, 1024)}
        size = defaults["size"]
        if size not in sizes:
            raise ValueError("图片尺寸须选择 832x1216、1216x832 或 1024x1024。")
        self.width, self.height = sizes[size]
        self.text_model = defaults.get("model", MODEL)
        if self.text_model not in (MODEL, V5_MODEL):
            raise ValueError("文生图模型须选择 V4.5 Full 或 V5 Full。")
        self.steps = defaults["steps"]
        if type(self.steps) is not int or not 1 <= self.steps <= 50:
            raise ValueError("生成步数必须是 1 至 50 的整数。")
        self.negative_prompt = defaults["negative_prompt"].strip()
        self._inflight = set()
        self._unregister_dashboard = None
        self._closing = False

    async def initialize(self):
        data_dir = StarTools.get_data_dir()
        self.store = await asyncio.to_thread(RecordStore, data_dir)
        defaults = build_payload("", self.negative_prompt, self.text_model, self.width, self.height, self.steps, None)
        self.templates = TemplateLibrary(self.store, self.owner, defaults)
        self._unregister_dashboard = register_dashboard(
            self.context, self.store, self.dashboard_user, self.templates
        )

    async def terminate(self):
        self._closing = True
        if self._unregister_dashboard is not None:
            self._unregister_dashboard()
        # 已提交的请求可能已经计费。重载时等有界的生成和投递结束再交接数据库。
        if self._inflight:
            await asyncio.gather(*list(self._inflight), return_exceptions=True)

    @filter.llm_tool(name="nai_generate")
    async def nai_generate(self, event: AstrMessageEvent, prompt: str):
        """仅当当前用户明确要求画一张新图时调用 NovelAI，每条消息可生成一张。收到未知结果时向用户报告当前记录。

        Args:
            prompt(string): 本次图片的完整正向提示词。
        """
        result = await self._generate(event, prompt)
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_style")
    async def nai_style(self, event: AstrMessageEvent, prompt: str, strength: float = 1.0, seed: int = -1):
        """以当前用户提供的一张图片为画风参考，用 NovelAI V5 生成用户描述的新画面。

        Args:
            prompt(string): 新画面描述，可用英文描述用户要求的内容。
            strength(number): 画风参考强度，默认 1.0，可选 0 到 5。
            seed(int): 默认 -1 为随机，可指定一个 32 位无符号种子。
        """
        result = await self._generate(event, prompt, operation="style", binding=(strength, seed, False))
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_character")
    async def nai_character(self, event: AstrMessageEvent, prompt: str, strength: float = 1.0,
                            seed: int = -1, same_outfit: bool = False):
        """用 V5 参考一张图中的角色，在用户指定的新服装或新场景中生成一张图。

        Args:
            prompt(string): 新场景、服装和动作的描述。
            strength(number): 角色参考强度，默认 1.0，范围 0 到 5。
            seed(int): 默认 -1 为随机，可指定 32 位无符号整数。
            same_outfit(boolean): 仅当用户希望沿用原服装时开启，默认关闭。
        """
        result = await self._generate(event, prompt, operation="character", binding=(strength, seed, same_outfit))
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_dual_reference")
    async def nai_dual_reference(self, event: AstrMessageEvent, prompt: str, character_strength: float = 1.0,
                                 style_strength: float = 1.0, seed: int = -1, same_outfit: bool = False):
        """用 V5 双图参考生成新场景：被回复的图片指定角色，本条附图指定画风。

        Args:
            prompt(string): 新画面的描述。
            character_strength(number): 角色强度，0 到 5，默认 1.0。
            style_strength(number): 画风强度，0 到 5，默认 1.0。
            seed(int): 默认 -1 为随机，也可指定 32 位无符号种子。
            same_outfit(boolean): 是否优先保留角色参考图中的服装，默认关闭。
        """
        binding = (character_strength, seed, same_outfit, style_strength)
        result = await self._generate(event, prompt, operation="dual", binding=binding)
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_from_template")
    async def nai_from_template(self, event: AstrMessageEvent, name: str, variables: dict,
                                version: int = 0, overrides: dict | None = None):
        """按用户指定的模板生成一张图。需要了解变量时先用 nai_template 的 get 动作。

        Args:
            name(string): 模板名。
            variables(object): 模板变量的文本值，如 {"subject":"violinist"}。
            version(int): 0 为当前版本，也可以指定旧版本。
            overrides(object): 仅本次明确覆盖的字段，如 steps、seed、prompt；双图模板可用 character_strength、style_strength 分别覆盖，默认空对象。
        """
        binding = (name, version, variables, {} if overrides is None else overrides)
        result = await self._generate(event, "", operation="template", binding=binding)
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_template")
    async def nai_template(self, event: AstrMessageEvent, action: str, name: str = "", details: dict | None = None):
        """管理账号持有人的文生图模板。先查看模板再按用户要求修改或归档。

        Args:
            action(string): list 列表，get 查看，save 从本会话文生图记录另存，create 新建，update 更新，archive 归档。
            name(string): 模板名称；列表时用空字符串。
            details(object): get 可传 version；save 传 run_id。save/create/update 可传 recipe（含 prompt、negative_prompt、steps、seed 等），变量写 {{subject}}。update/archive 须传当前 version。
        """
        error = self._access_error(event)
        if error:
            return error
        if details is None:
            details = {}
        if not isinstance(details, dict):
            return "模板操作参数须为对象。"
        try:
            data = await asyncio.to_thread(self._manage_template, event.unified_msg_origin, action, name, details)
        except ValueError as exc:
            return str(exc)
        return json.dumps(data, ensure_ascii=False)

    def _manage_template(self, origin, action, name, details):
        if action == "list":
            return self.store.list_templates(self.owner)
        version = details.get("version", 0)
        if action == "get":
            return public_version(self.templates.get(name, version))
        if action in ("update", "archive") and (type(version) is not int or version < 1):
            raise ValueError("请先获取当前模板版本。")
        if action == "archive":
            row = self.templates.get(name, version)
            self.store.archive_template(self.owner, row["name"], version)
            return {"name": name, "archived": True}
        if action not in ("save", "create", "update"):
            raise ValueError("未知的模板操作。")
        run_id = details.get("run_id") if action == "save" else None
        if action == "save" and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("请提供来源记录编号。")
        rev = self.templates.save(name, version if action == "update" else 0, run_id,
                                  details.get("recipe", {}), origin)
        return {"name": name, "version": rev}

    @filter.llm_tool(name="nai_edit")
    async def nai_edit(self, event: AstrMessageEvent, prompt: str):
        """用户明确要求修改整张图时调用；用户指定蒙版或要求蒙版局部重绘时调用 nai_inpaint。

        Args:
            prompt(string): 用英文描述修改后的目标画面，包含应保留的主体与风格。插件从当前消息取得源图。
        """
        result = await self._generate(event, prompt, operation="edit")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_inpaint")
    async def nai_inpaint(self, event: AstrMessageEvent, prompt: str):
        """用户回复原图并附上蒙版、或明确请求蒙版局部重绘时调用。缺少蒙版时返回补图提示。

        Args:
            prompt(string): 用英文描述选区内期望出现的内容及与原图一致的画风。
        """
        result = await self._generate(event, prompt, operation="inpaint")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_remove_background")
    async def nai_remove_background(self, event: AstrMessageEvent, keep: str = ""):
        """用户要求去背景或抠图时调用。指定保留对象时用 V5 图生图生成透明前景。

        Args:
            keep(string): 仅在用户明确指定保留对象时用英文描述这些对象，普通去背景留空。
        """
        result = await self._remove_background(event, keep.strip())
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_lineart")
    async def nai_lineart(self, event: AstrMessageEvent):
        """从用户回复、附上或按编号指定的已有图片提取线稿，使用 NovelAI Director Tools 的 Line Art。"""
        result = await self._generate(event, "", operation="lineart")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_sketch")
    async def nai_sketch(self, event: AstrMessageEvent):
        """用户希望把已有图片转成草稿或素描时，使用 NovelAI Director Tools Sketch。"""
        result = await self._generate(event, "", operation="sketch")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_declutter")
    async def nai_declutter(self, event: AstrMessageEvent):
        """用户要求自动清理已有图片中的杂物、悬浮文字或杂线时，使用 NovelAI Declutter。"""
        result = await self._generate(event, "", operation="declutter")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_colorize")
    async def nai_colorize(self, event: AstrMessageEvent, prompt: str = ""):
        """使用 NovelAI Director Tools Colorize 给已有线稿上色。

        Args:
            prompt(string): 用户明确指定的配色，用英文标签描述；只说上色时留空。
        """
        result = await self._generate(event, prompt, operation="colorize")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_emotion")
    async def nai_emotion(self, event: AstrMessageEvent, expression: str, strength: int = 0, prompt: str = ""):
        """用户明确要求修改已有图片的人物表情时，用 NovelAI Director Tools Emotion 改图。

        Args:
            expression(string): 单个官方表情名，如 surprised、happy、sad，也接受对应的中文名称。
            strength(int): 默认 0（正常），1 到 5 依次减弱。
            prompt(string): 用户额外指定的画面要求，用英文描述，默认留空。
        """
        result = await self._generate(event, prompt, operation="emotion", binding=(expression, strength))
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_upscale")
    async def nai_upscale(self, event: AstrMessageEvent):
        """用户明确要求提高一张已有图片的分辨率时调用。回复图片、单独附图或给出图片编号即可，倍率由服务决定。"""
        result = await self._generate(event, "", operation="upscale")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_reroll")
    async def nai_reroll(self, event: AstrMessageEvent):
        """用户回复已有成图并明确要求只换种子再画一张时，复用该次实际生成参数。"""
        result = await self._generate(event, "", operation="reroll")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_reprompt")
    async def nai_reprompt(self, event: AstrMessageEvent, prompt: str):
        """用户回复一条成图并要求只改正向提示词时，保留该次种子与全部其他参数。

        Args:
            prompt(string): 用户要求的完整替换提示词，保留原文。
        """
        result = await self._generate(event, prompt, operation="reprompt")
        return json.dumps(result, ensure_ascii=False)

    @filter.llm_tool(name="nai_image")
    async def nai_image(self, event: AstrMessageEvent, image_or_run_id: str):
        """将当前会话中已保存的原图重新发送给用户。

        Args:
            image_or_run_id(string): 原消息或 Dashboard 中的图片编号或生成记录编号。
        """
        result = await self._resend(event, image_or_run_id)
        return json.dumps(result, ensure_ascii=False)

    @filter.command("nai")
    async def draw_command(self, event: AstrMessageEvent, prompt: GreedyStr):
        """用 NovelAI 根据提示词生成一张图。"""
        result = await self._generate(event, prompt)
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.regex(STYLE_REPLY.pattern)
    async def style_reply(self, event: AstrMessageEvent):
        """回复画风参考图并描述新画面。"""
        match = STYLE_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            await self._run_image_reply(event, "style", match["prompt"], require_reply=False)

    @filter.command("nai_style")
    async def style_command(self, event: AstrMessageEvent, description: GreedyStr):
        """回复一张参考图，或用本会话的图片编号指定参考图。"""
        result = await self._generate(event, IMAGE_ID.sub("", description).strip(), operation="style")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.regex(CHARACTER_REPLY.pattern)
    async def character_reply(self, event: AstrMessageEvent):
        """回复角色图并描述新画面。"""
        match = CHARACTER_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            await self._run_image_reply(event, "character", match["prompt"], require_reply=False)

    @filter.command("nai_character")
    async def character_command(self, event: AstrMessageEvent, description: GreedyStr):
        """按回复、附件或同一会话的图片编号指定角色参考图。"""
        result = await self._generate(event, IMAGE_ID.sub("", description).strip(), operation="character")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.regex(DUAL_REPLY.pattern)
    async def dual_reference_reply(self, event: AstrMessageEvent):
        """回复角色图，并随新消息附画风图。"""
        match = DUAL_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            await self._run_image_reply(event, "dual", match["prompt"], require_reply=False)

    @filter.command("nai_dual_reference")
    async def dual_reference_command(self, event: AstrMessageEvent, description: GreedyStr):
        """用被回复的角色图和附上的画风图生成新画面。"""
        result = await self._generate(event, description, operation="dual")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.regex(TEMPLATE_SCENE.pattern)
    async def template_scene_reply(self, event: AstrMessageEvent):
        """在聊天中用具名模板生成一个新场景。"""
        match = TEMPLATE_SCENE.fullmatch(event.get_message_str().strip())
        if match:
            binding = (match["name"].strip(), 0, match["scene"].strip(), {}, True)
            await self._run_image_reply(event, "template", binding=binding, require_reply=False)

    @filter.command("nai_tpl")
    async def template_command(self, event: AstrMessageEvent, arguments: GreedyStr):
        """按名称使用模板，可在名称后附变量 JSON。"""
        name, brace, tail = arguments.partition("{")
        try:
            values = json.loads(brace + tail) if brace else {}
        except ValueError:
            yield event.plain_result('变量格式示例：/nai_tpl 水彩头像 {"subject":"black cat"}')
            return
        result = await self._generate(event, "", operation="template", binding=(name.strip(), 0, values, {}))
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_edit")
    async def edit_command(self, event: AstrMessageEvent, description: GreedyStr):
        """回复单张图片或指定已存图片编号，用后面的描述改图。"""
        prompt = IMAGE_ID.sub("", description).strip()
        result = await self._generate(event, prompt, operation="edit")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_inpaint")
    async def inpaint_command(self, event: AstrMessageEvent, description: GreedyStr):
        """回复原图、随消息附上一张蒙版，然后描述要重绘的内容。"""
        result = await self._generate(event, description, operation="inpaint")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    async def _remove_background(self, event, keep):
        return await self._generate(event, keep, operation="cutout" if keep else "bg-removal")

    @filter.regex(REMOVE_BG_REPLY.pattern)
    async def remove_background_reply(self, event: AstrMessageEvent):
        """回复图片去背景，可指定同时保留人物和伞。"""
        match = REMOVE_BG_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            keep = PERSON_AND_UMBRELLA if match["umbrella"] else ""
            await self._run_image_reply(event, "cutout" if keep else "bg-removal", keep)

    @filter.regex(r"^提取线稿[。！!]?\Z")
    async def line_art_reply(self, event: AstrMessageEvent):
        """回复原图说“提取线稿”，直接返回线稿 PNG。"""
        await self._run_image_reply(event, "lineart")

    @filter.regex(r"^转成草稿[。！!]?\Z")
    async def sketch_reply(self, event: AstrMessageEvent):
        """把当前附图或回复的图片转成草稿，缺图时提示补图。"""
        await self._run_image_reply(event, "sketch", require_reply=False)

    @filter.regex(r"^清理杂物[。！!]?\Z")
    async def declutter_reply(self, event: AstrMessageEvent):
        """回复图片说“清理杂物”，返回官方 Declutter 处理后的 PNG。"""
        await self._run_image_reply(event, "declutter", require_reply=False)

    @filter.regex(r"^上色[。！!]?\Z")
    async def colorize_reply(self, event: AstrMessageEvent):
        """回复线稿说“上色”，使用官方默认配色。"""
        await self._run_image_reply(event, "colorize")

    @filter.regex(EMOTION_REPLY.pattern)
    async def emotion_reply(self, event: AstrMessageEvent):
        """回复人物图说“把表情改成惊讶”，直接返回表情修改结果。"""
        match = EMOTION_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            await self._run_image_reply(event, "emotion", binding=(match["expression"], 0))

    async def _run_image_reply(self, event, operation, prompt="", *, binding=None, require_reply=True):
        if require_reply and not any(isinstance(part, Reply) for part in event.get_messages()):
            return
        if self._access_error(event):
            return
        result = await self._generate(event, prompt, operation=operation, binding=binding)
        if not result.get("sent_now"):
            await event.send(event.plain_result(result["message"]))
        event.stop_event()

    @filter.command("nai_shaft_preview")
    async def shaft_preview_command(self, event: AstrMessageEvent):
        """回复底图，离线预览已存人物抠图和从原图恢复的伞杆。"""
        result = await self._generate(event, "", operation="shaft-preview")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_remove_background")
    async def remove_background_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """回复图片去背景，亦可在命令后提供一张图片的编号。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("请回复一张图，或使用 /nai_remove_background 图片编号。")
            return
        result = await self._generate(event, "", operation="bg-removal")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_lineart")
    async def line_art_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """回复图片提取线稿，或提供同一会话中的图片编号。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("请回复一张图，或使用 /nai_lineart 图片编号。")
            return
        result = await self._generate(event, "", operation="lineart")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_sketch")
    async def sketch_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """回复一张图转成草稿，也可提供同一会话中的图片编号。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("请回复一张图，或使用 /nai_sketch 图片编号。")
            return
        result = await self._generate(event, "", operation="sketch")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_declutter")
    async def declutter_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """清理回复的图片，或提供同一会话中的图片编号。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("请回复一张图，或使用 /nai_declutter 图片编号。")
            return
        result = await self._generate(event, "", operation="declutter")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_colorize")
    async def colorize_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """回复线稿上色，或在命令后提供同一会话中的线稿编号。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("请回复一张线稿，或使用 /nai_colorize 图片编号。")
            return
        result = await self._generate(event, "", operation="colorize")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_emotion")
    async def emotion_command(self, event: AstrMessageEvent, arguments: GreedyStr):
        """回复图片并指定表情名，也可附上同一会话的图片编号。"""
        expression = IMAGE_ID.sub("", arguments).strip()
        result = await self._generate(event, "", operation="emotion", binding=(expression, 0))
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.command("nai_upscale")
    async def upscale_command(self, event: AstrMessageEvent, reference: GreedyStr):
        """放大引用图片、随消息附上的图片或指定编号的图片。"""
        if reference.strip() and not IMAGE_ID.fullmatch(reference.strip()):
            yield event.plain_result("回复图片使用 /nai_upscale，或在命令后提供一个原图编号。放大倍率由服务决定。")
            return
        result = await self._generate(event, "", operation="upscale")
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    @filter.regex(r"^只换种子[，,、\s]*再画一张[。！!]?\Z")
    async def reroll_reply(self, event: AstrMessageEvent):
        """回复一条成图消息，只替换上次请求的种子。"""
        await self._run_image_reply(event, "reroll", require_reply=False)

    @filter.regex(REPROMPT_REPLY.pattern)
    async def reprompt_reply(self, event: AstrMessageEvent):
        """回复一条成图消息，用给定文字替换正向提示词。"""
        match = REPROMPT_REPLY.fullmatch(event.get_message_str().strip())
        if match:
            await self._run_image_reply(event, "reprompt", match["prompt"] or "", require_reply=False)

    @filter.command("nai_resend")
    async def resend_command(self, event: AstrMessageEvent, image_or_run_id: str):
        """按图片或记录编号重发当前会话中的原图。"""
        result = await self._resend(event, image_or_run_id)
        if not result.get("sent_now"):
            yield event.plain_result(result["message"])

    def _access_error(self, event):
        if self._closing:
            return "插件正在重载，请稍后再试。"
        if isinstance(event, CronMessageEvent):
            return "请在聊天中直接提出请求。"
        sender = event.get_sender_id()
        platform = event.get_platform_id()
        if not sender or not platform:
            return "当前平台没有提供可绑定的聊天身份。"
        identity = f"{platform}:{sender}"
        if not self.owner:
            return f"尚未绑定账号持有人。本次聊天身份为 {identity}，请在插件配置中填写。"
        if identity != self.owner:
            return "当前聊天身份没有使用此 NovelAI 账号的权限。"
        return None

    async def _generate(self, event, prompt, *, operation="generate", binding=None):
        error = self._access_error(event)
        if error:
            return {"message": error}
        if not self.token and operation != "shaft-preview":
            return {"message": "尚未配置中转站内 Key。" if self.base_url else "尚未配置 NovelAI Persistent API Token。"}
        if operation == "reprompt" and (not isinstance(prompt, str) or not prompt.strip()):
            return {"message": "请在“只改提示词”后填写新的正向提示词。"}
        if not isinstance(prompt, str) or (
            not prompt.strip() and operation not in (*DIRECTOR_OPERATIONS, "upscale", "shaft-preview", "template", "style", "character", "dual", "reroll")
        ):
            return {"message": "请描述希望得到的画面，例如：黑猫戴着蓝色围巾。"}
        message_id = getattr(event.message_obj, "message_id", None)
        if message_id is None or not str(message_id).strip():
            return {"message": "当前平台没有提供消息编号，无法安全提交本次生成。"}
        task = asyncio.create_task(
            self._generate_and_send(event, str(message_id), prompt.strip(), operation, binding)
        )
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)
        # 工具超时可能先于上游响应，仍须把该次请求的结果存入原记录。
        return await asyncio.shield(task)

    async def _prepare_request(self, event, prompt, operation, binding=None):
        if operation in ("style", "character"):
            prompt, strength, seed, description, _ = reference_request(prompt, binding, operation)
            reference = await resolve_source(event, self.store, operation=operation)
            payload = build_reference_payload(prompt, self.negative_prompt, self.width, self.height,
                                              self.steps, seed, reference.asset_id, strength, description)
            return payload, reference, None
        if operation == "shaft-preview":
            source = await resolve_source(event, self.store, operation=operation)
            reference = await asyncio.to_thread(
                self.store.find_masked_cutout, source.sha256, event.unified_msg_origin, event.get_sender_id()
            )
            if reference is None:
                raise ValueError("本会话没有这张原图对应的人物抠图，离线预览需要已有的 NAI Masked 版本。")
            path = self.store.image_path(reference["run_id"], reference["asset_id"])
            source.protected_png = await asyncio.to_thread(read_protected_cutout, path, reference["sha256"])
            return {"action": operation, "image": source.asset_id, "protected_cutout": reference}, source, None
        if operation == "upscale" or operation in DIRECTOR_OPERATIONS:
            options = emotion_parameters(*binding, prompt) if operation == "emotion" else {}
            source = await resolve_source(event, self.store, operation=operation)
            if operation in DIRECTOR_OPERATIONS:
                snapshot = {"action": operation, "req_type": operation, "image": source.asset_id,
                            "width": source.width, "height": source.height, **options}
                if operation == "colorize":
                    snapshot.update(prompt=prompt, defry=0)
                return snapshot, source, None
            snapshot = {"action": "upscale", "model": V5_MODEL, "image": source.asset_id,
                        "declared_blur_sigma": 0.0}
            return snapshot, source, None
        source = mask = None
        model = self.text_model
        protected = None
        negative = self.negative_prompt
        if operation == "cutout":
            source = await resolve_source(event, self.store, operation=operation)
            if prompt == PERSON_AND_UMBRELLA:
                protected = await asyncio.to_thread(
                    self.store.find_masked_cutout, source.sha256, event.unified_msg_origin, event.get_sender_id()
                )
            model = V5_MODEL
            prompt = (
                f"2.5::transparent background::, has alpha, alpha transparency, isolated foreground, {prompt}. "
                "Preserve the original framing, pose, face, colors, clothing and linework. "
                "Remove the entire environment, including scenery visible through transparent materials. "
                "Keep translucent highlights and fine outlines on a clear alpha background."
            )
            if protected:
                path = self.store.image_path(protected["run_id"], protected["asset_id"])
                await asyncio.to_thread(prepare_protected_cutout, source, path, protected["sha256"])
                prompt = (
                    "2.5::transparent background::, has alpha, alpha transparency, isolated anime illustration, "
                    "one person holding one open umbrella. One continuous thin shaft follows the reference angle "
                    "from the umbrella hub into the gripping fingers, with the handle extending below the hand. "
                    "Keep the existing pose, framing and umbrella material. Preserve fine ribs and rim highlights. "
                    "For clear vinyl, leave the spaces between ribs see-through."
                )
                exclusions = ("background scenery, tram, train, buildings, street, pavement, "
                              "checkered background, duplicate person, detached handle")
                negative = f"{negative}, {exclusions}" if negative else exclusions
        elif operation != "generate":
            source, mask = await resolve_edit_inputs(event, self.store, require_mask=operation == "inpaint")
            model = INPAINT_MODEL if mask else MODEL
        payload = build_payload(
            prompt, negative, model, source.width if source else self.width,
            source.height if source else self.height, self.steps, secrets.randbits(32),
        )
        if source:
            payload["action"] = "infill" if mask else "img2img"
            payload["parameters"].update(image=source.asset_id, strength=1.0 if mask else 0.55,
                                         noise=0.0, extra_noise_seed=payload["parameters"]["seed"])
        if operation == "cutout":
            payload["parameters"].update(strength=0.48 if protected else 0.62, straight_alpha=True,
                                         tag_hint_transparent_background=True)
            if protected:
                payload["protected_cutout"] = protected
        if mask:
            payload["parameters"].update(mask=mask.asset_id, add_original_image=False)
        return payload, source, mask

    async def _generate_and_send(self, event, message_id, prompt, operation, binding):
        origin, sender = event.unified_msg_origin, event.get_sender_id()
        source = mask = trace = None
        references = {}
        previous_run_id = None
        prompt_override = prompt if operation == "reprompt" else None
        try:
            if operation != "generate":
                # A redelivered message may outlive its temporary attachment.
                previous = await asyncio.to_thread(self.store.get_for_message, origin, sender, message_id)
                if previous:
                    return self._existing_result(previous)
            try:
                if operation in ("reroll", "reprompt"):
                    parent = await resolve_reroll_parent(event, self.store)
                    previous_run_id = parent["run_id"]
                    payload, source, mask, references = await asyncio.to_thread(
                        prepare_variation, self.store, parent, prompt=prompt_override,
                    )
                    if payload["action"] == "img2img" and payload["parameters"].get("tag_hint_transparent_background"):
                        operation = "cutout"
                elif operation == "template":
                    payload, trace, references = await asyncio.to_thread(self.templates.prepare, *binding, origin=origin)
                    if len(references) == 1:
                        # Single-reference runs retain their original storage and dashboard format.
                        _, source = references.popitem()
                elif operation == "dual":
                    prompt, strength, seed, mode, style_strength = reference_request(prompt, binding, operation)
                    references = await resolve_reference_pair(event, self.store)
                    payload = build_reference_payload(
                        prompt, self.negative_prompt, self.width, self.height, self.steps, seed,
                        references["character"].asset_id, strength, mode,
                        style_reference=(references["style"].asset_id, style_strength),
                    )
                else:
                    payload, source, mask = await self._prepare_request(event, prompt, operation, binding)
            except (ValueError, OSError) as exc:
                note = str(exc) if isinstance(exc, ValueError) else "无法读取原图，请重新附图。"
                return {"message": note}
            record, created = await asyncio.to_thread(
                self.store.reserve, origin, sender, message_id, payload, source=source, mask=mask,
                template=trace, references=references, previous_run_id=previous_run_id, prompt_override=prompt_override,
            )
        except (OSError, sqlite3.Error) as exc:
            self.logger.warning("无法创建生成记录：%s", type(exc).__name__)
            return {"message": "本地记录库不可写，本次生成未提交。"}
        if not created:
            return self._existing_result(record)
        run_id = record["run_id"]
        variants = None
        try:
            # SQLite stores the source asset ID; only the upstream request carries pixels.
            if operation == "shaft-preview":
                try:
                    png = await asyncio.to_thread(shaft_preview_png, source.original, source.protected_png)
                except (ValueError, OSError) as exc:
                    raise GenerationError(f"离线伞杆预览失败：{exc}") from exc
            elif operation in DIRECTOR_OPERATIONS:
                body = {"req_type": payload["req_type"], "image": source.encoded,
                        "width": source.width, "height": source.height}
                if operation in ("colorize", "emotion"):
                    body.update(prompt=payload["prompt"], defry=payload["defry"])
                    render = change_emotion if operation == "emotion" else colorize_image
                    png = await render(self.token, body, base_url=self.base_url)
                elif operation == "lineart":
                    png = await extract_line_art(self.token, body, base_url=self.base_url)
                elif operation == "sketch":
                    png = await sketch_image(self.token, body, base_url=self.base_url)
                elif operation == "declutter":
                    png = await declutter_image(self.token, body, base_url=self.base_url)
                else:
                    variants = await remove_background(self.token, body, source.display_size, base_url=self.base_url)
                    png = variants.pop("masked")
            elif operation == "upscale":
                body = {"model": payload["model"], "image": source.encoded,
                        "declared_blur_sigma": payload["declared_blur_sigma"]}
                png = await upscale_image(self.token, body, source.display_size, base_url=self.base_url)
            else:
                payload.pop("protected_cutout", None)  # Local provenance is already archived.
                if references:
                    payload["parameters"]["director_reference_images"] = [
                        references[role].encoded for role in ("character", "style")
                    ]
                elif source and payload["parameters"].get("director_reference_images"):
                    payload["parameters"]["director_reference_images"] = [source.encoded]
                elif source:
                    payload["parameters"]["image"] = source.encoded
                if mask:
                    payload["parameters"]["mask"] = mask.encoded
                png = await generate_image(self.token, payload, base_url=self.base_url)
                if operation == "cutout":
                    png = await asyncio.to_thread(finish_cutout, png, (source.width, source.height),
                                                  source.content_box, source.display_size, source.protected_png)
        except GenerationError as exc:
            status = "unknown" if exc.uncertain else "failed"
            self.store.fail(run_id, status, str(exc))
            return {"run_id": run_id, "status": status, "message": f"{exc}（记录 {run_id}）"}
        except asyncio.CancelledError:
            self.store.fail(run_id, "unknown", "生成任务被中断，上游结果未知。")
            raise
        if mask:
            try:
                png = await asyncio.to_thread(finish_inpaint, png, source, mask)
            except (ValueError, OSError) as exc:
                note = f"上游已响应，无法合成局部重绘结果（{type(exc).__name__}）。"
                self.store.fail(run_id, "unknown", note)
                return {"run_id": run_id, "status": "unknown", "message": f"{note} 记录 {run_id}"}
        try:
            record = await asyncio.to_thread(self.store.complete, run_id, png, variants=variants)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.logger.warning("记录 %s 存档失败：%s", run_id, type(exc).__name__)
            note = "生成已有响应，本地存档失败。"
            self.store.fail(run_id, "storage_failed", note)
            return {"run_id": run_id, "status": "storage_failed", "message": f"{note} 记录 {run_id}"}
        return await self._send_image(event, record)

    async def _resend(self, event, image_or_run_id):
        error = self._access_error(event)
        if error:
            return {"message": error}
        if not isinstance(image_or_run_id, str):
            return {"message": "请输入图片或记录编号。"}
        identifier = image_or_run_id.strip()
        record = self.store.get(identifier) or self.store.get_by_asset(identifier)
        if (not record or record["origin"] != event.unified_msg_origin
                or record["sender"] != event.get_sender_id()):
            return {"message": "当前会话没有这张图片的记录。"}
        if record["status"] != "succeeded":
            return self._summary(record, f"记录状态为 {record['status']}，尚无可发送图片。")
        return await self._send_image(event, record)

    async def _send_image(self, event, record):
        run_id = record["run_id"]
        try:
            path = self.store.image_path(run_id, record["asset_id"])
            caption = f"记录 {run_id}\n图片 {record['asset_id']}"
            async with asyncio.timeout(30):
                await event.send(event.image_result(str(path)).message(caption))
        except Exception as exc:
            # 平台适配器的投递异常各不相同；只向日志记录类型，避免输出消息或凭据。
            self.logger.warning("记录 %s 回图失败：%s", run_id, type(exc).__name__)
            self.store.mark_delivery(run_id, "failed")
            return self._summary({**record, "delivery": "failed"},
                                 f"回图失败，记录 {run_id}。可用 /nai_resend {run_id} 重发。")
        self.store.mark_delivery(run_id, "sent")
        return {**self._summary({**record, "delivery": "sent"}, "原图已提交到当前聊天。"),
                "sent_now": True}

    def _existing_result(self, record):
        note = f"这条消息已有记录 {record['run_id']}，状态 {record['status']}。"
        return self._summary(record, note)

    @staticmethod
    def _summary(record, message):
        return {
            "run_id": record["run_id"],
            "asset_id": record["asset_id"],
            "status": record["status"],
            "delivery": record["delivery"],
            "message": message,
        }
