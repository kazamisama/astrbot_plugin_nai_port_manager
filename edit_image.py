"""Resolve a chat image and prepare a single NovelAI img2img input."""

import asyncio
import base64
import hashlib
import math
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from astrbot.api.message_components import File, Image as ChatImage, Plain, Reply
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .novelai import DIRECTOR_OPERATIONS, reference_inputs


IMAGE_ID = re.compile(r"(?<![a-zA-Z0-9_])(?:(?:img|run)_[0-9a-f]{32}|src_[0-9a-f]{64})(?![a-zA-Z0-9_])")
CANVASES = ((832, 1216), (1024, 1024), (1216, 832))
MAX_INPUT_BYTES = 24 * 1024 * 1024


@dataclass
class EditSource:
    asset_id: str
    parent_run_id: str | None
    message_id: str
    sha256: str
    filename: str
    mime_type: str
    original: bytes
    width: int
    height: int
    encoded: str
    display_size: tuple[int, int]
    content_box: tuple[int, int, int, int]
    protected_png: bytes | None = None


@dataclass
class EditMask:
    asset_id: str
    message_id: str
    sha256: str
    filename: str
    mime_type: str
    original: bytes
    encoded: str
    selection: Image.Image


def fit_canvas(image, size, method, background):
    fitted = ImageOps.contain(image, size, method)
    if min(fitted.size) == 0:
        raise ValueError("图片长宽比过大，无法放入生成画布。")
    x = round((size[0] - fitted.width) / 2)
    y = round((size[1] - fitted.height) / 2)
    box = (x, y, x + fitted.width, y + fitted.height)
    if fitted.size == size:
        return fitted, box
    canvas = Image.new(image.mode, size, background)
    canvas.paste(fitted, (x, y))
    return canvas, box


# V5 Precise Reference uses the nearest log-aspect bucket on a 64-pixel grid.
_STYLE_LANDSCAPES = tuple((w, (1024 * 1024 // (64 * w)) * 64) for w in range(1024, 4097, 64))
_STYLE_BUCKETS = tuple((h, w) for w, h in reversed(_STYLE_LANDSCAPES[1:])) + _STYLE_LANDSCAPES


def prepare_style_image(image):
    ratio = math.log(image.width / image.height)
    width, height = min(_STYLE_BUCKETS, key=lambda size: abs(math.log(size[0] / size[1]) - ratio))
    scale = max(width / image.width, height / image.height)
    scaled_w = max(width, math.floor(image.width * scale + 0.5))
    scaled_h = max(height, math.floor(image.height * scale + 0.5))
    left, top = (scaled_w - width) // 2, (scaled_h - height) // 2
    # Crop in source coordinates so even a narrow panorama needs only the final canvas.
    box = (left * image.width / scaled_w, top * image.height / scaled_h,
           (left + width) * image.width / scaled_w, (top + height) * image.height / scaled_h)
    return image.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS, box=box)


def prepare_source(path: Path, message_id: str, parent: dict | None, operation="edit") -> EditSource:
    with path.open("rb") as stream:
        original = stream.read(MAX_INPUT_BYTES + 1)
    if len(original) > MAX_INPUT_BYTES:
        raise ValueError("源图超过 24 MiB，请缩小后重新发送。")
    digest = hashlib.sha256(original).hexdigest()
    if parent and digest != parent["sha256"]:
        raise ValueError("原图与生成记录的哈希不符，请检查本地存档。")
    try:
        with Image.open(BytesIO(original), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("源图超过 2400 万像素，请缩小后重新发送。")
            fmt = image.format
            if operation == "upscale" and image.width * image.height > 3_145_728:
                raise ValueError("本插件接受最多 3,145,728 像素的放大输入。")
            upright = ImageOps.exif_transpose(image)
            if operation in ("shaft-preview", "reroll"):
                width, height = upright.size
                content_box = (0, 0, width, height)
                prepared = None
            elif operation in ("style", "character"):
                prepared = prepare_style_image(upright)
                width, height = prepared.size
                content_box = (0, 0, width, height)
            elif operation == "upscale" or operation in DIRECTOR_OPERATIONS:
                width, height = upright.size
                area = width * height
                if operation in DIRECTOR_OPERATIONS and not 1_011_712 <= area <= 3_143_728:
                    budget = 1_048_576 if area < 1_011_712 else 3_143_728
                    factor = math.sqrt(budget / area)
                    width, height = int(width * factor), int(height * factor)
                    if min(width, height) < 1:
                        raise ValueError("图片长宽比过大，无法用于此项编辑。")
                content_box = (0, 0, width, height)
                prepared = upright.convert("RGBA")
                if prepared.size != (width, height):
                    prepared = prepared.resize((width, height), Image.Resampling.LANCZOS)
            else:
                ratio = upright.width / upright.height
                width, height = min(CANVASES, key=lambda size: abs(math.log(size[0] / size[1] / ratio)))
                rgba = upright.convert("RGBA")
                if operation == "cutout":
                    prepared, content_box = fit_canvas(rgba, (width, height), Image.Resampling.LANCZOS, (0, 0, 0, 0))
                else:
                    canvas = Image.new("RGB", rgba.size, "white")
                    canvas.paste(rgba, mask=rgba.getchannel("A"))
                    prepared, content_box = fit_canvas(canvas, (width, height), Image.Resampling.LANCZOS, "white")
            output = BytesIO()
            if prepared is not None:
                prepared.save(output, format="PNG")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法解码源图，请使用完整的 PNG、JPEG 或 WebP 图片。") from exc
    extension = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[fmt]
    asset_id = parent["asset_id"] if parent else f"src_{digest}"
    return EditSource(
        asset_id, parent["run_id"] if parent else None, message_id, digest,
        path.name if parent else f"{asset_id}.{extension}", Image.MIME[fmt], original,
        width, height, base64.b64encode(output.getvalue()).decode("ascii"), upright.size, content_box,
    )


def archived_reference_assets(store, payload, run_id):
    expected = {role: ref["asset_id"] for role, ref in reference_inputs(payload).items()}
    assets = {}
    if len(expected) == 2:
        assets = {row["role"]: row for row in store.get_references(run_id)}
    elif expected:
        source = store.get_source(run_id)
        if source:
            assets[next(iter(expected))] = source
    if not assets or {role: asset["asset_id"] for role, asset in assets.items()} != expected:
        raise ValueError("参考图编号或用途与来源记录不符，请检查存档。")
    return assets


def restore_source(store, asset, operation):
    parent = {"run_id": asset["parent_run_id"], "asset_id": asset["asset_id"], "sha256": asset["sha256"]}
    return prepare_source(store.images / asset["filename"], asset["message_id"], parent, operation)


def restore_references(store, payload, run_id):
    assets = archived_reference_assets(store, payload, run_id)
    try:
        return {role: restore_source(store, asset, role) for role, asset in assets.items()}
    except FileNotFoundError:
        raise ValueError("参考图文件缺失，请检查本地存档。") from None


def read_protected_cutout(path, expected_hash):
    protected_png = path.read_bytes()
    if hashlib.sha256(protected_png).hexdigest() != expected_hash:
        raise ValueError("已存人物抠图的哈希与记录不符。")
    return protected_png


def prepare_protected_cutout(source, path, expected_hash):
    protected_png = read_protected_cutout(path, expected_hash)
    with Image.open(BytesIO(protected_png), formats=["PNG"]) as protected:
        if protected.size != source.display_size:
            raise ValueError("已存人物抠图与原图显示尺寸不一致。")
        layer, _ = fit_canvas(protected.convert("RGBA"), (source.width, source.height),
                              Image.Resampling.LANCZOS, (0, 0, 0, 0))
    with Image.open(BytesIO(base64.b64decode(source.encoded))) as scene:
        # Faint dark strokes guide the position of the shaft and ribs without feeding in the opaque street.
        luma = scene.convert("L")
        strokes = ImageChops.subtract(luma.filter(ImageFilter.MaxFilter(11)), luma)
        strokes = strokes.point(lambda level: min(110, (level - 20) * 2) if level > 20 else 0)
        hint = scene.convert("RGBA")
        hint.putalpha(ImageChops.darker(strokes, hint.getchannel("A")))
        guide = Image.alpha_composite(hint, layer)
    output = BytesIO()
    guide.save(output, format="PNG")
    source.encoded = base64.b64encode(output.getvalue()).decode("ascii")
    source.protected_png = protected_png


def prepare_mask(path: Path, message_id: str, source: EditSource) -> EditMask:
    with path.open("rb") as stream:
        original = stream.read(MAX_INPUT_BYTES + 1)
    if len(original) > MAX_INPUT_BYTES:
        raise ValueError("蒙版超过 24 MiB，请缩小后重试。")
    try:
        with Image.open(BytesIO(original), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("蒙版超过 2400 万像素。")
            fmt = image.format
            upright = ImageOps.exif_transpose(image)
            if upright.size != source.display_size:
                w, h = source.display_size
                raise ValueError(f"蒙版须与原图的显示尺寸相同：{w}×{h}。")
            rgba = upright.convert("RGBA")
            red, green, blue, alpha = rgba.split()
            if alpha.getextrema()[0] < 255:
                selection = alpha
            else:
                if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
                    raise ValueError("请上传黑白蒙版，或用透明背景标出要重绘的区域。")
                selection = red
            binary = selection.point(lambda value: 255 if value >= 128 else 0)
            if binary.getextrema() != (0, 255):
                raise ValueError("蒙版须同时包含重绘区和保留区。")
            canvas, _ = fit_canvas(binary, (source.width, source.height), Image.Resampling.NEAREST, 0)
            # V4.5 takes one mask pixel per 8×8 image pixels. Mark every touched cell.
            cells = canvas.resize((source.width // 8, source.height // 8), Image.Resampling.BOX)
            cells = cells.point(lambda value: 255 if value else 0)
            if cells.getextrema() != (0, 255):
                raise ValueError("选区映射到生成画布后过小，或覆盖了整张图。")
            output = BytesIO()
            Image.merge("RGBA", (cells, cells, cells, cells)).save(output, format="PNG")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法解码蒙版，请使用完整的 PNG、JPEG 或 WebP。") from exc
    digest = hashlib.sha256(original).hexdigest()
    asset_id = f"mask_{digest}"
    ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[fmt]
    return EditMask(asset_id, message_id, digest, f"{asset_id}.{ext}", Image.MIME[fmt],
                    original, base64.b64encode(output.getvalue()).decode("ascii"), binary.convert("1"))


def finish_inpaint(png: bytes, source: EditSource, mask: EditMask) -> bytes:
    # Diffusion can change unmasked pixels slightly. Restore the protected area
    # at the source resolution using the user's mask, not the coarser model grid.
    with Image.open(BytesIO(png), formats=["PNG"]) as result:
        if result.size != (source.width, source.height):
            raise ValueError("返回图片尺寸与局部重绘画布不一致。")
        patch = result.convert("RGBA").crop(source.content_box)
        patch = patch.resize(source.display_size, Image.Resampling.LANCZOS)
    with Image.open(BytesIO(source.original)) as original:
        merged = ImageOps.exif_transpose(original).convert("RGBA")
    merged.paste(patch, (0, 0), mask.selection)
    # A transformed image must not inherit stale EXIF or metadata from its source.
    merged.info.clear()
    output = BytesIO()
    merged.save(output, format="PNG")
    return output.getvalue()


async def resolve_edit_inputs(event, store, *, require_mask=False):
    components = event.get_messages()
    has_reply = any(isinstance(part, Reply) for part in components)
    attached = [part for part in components if isinstance(part, (ChatImage, File))]
    masked = require_mask or (has_reply and bool(attached))
    if masked and (not has_reply or len(attached) != 1):
        raise ValueError("局部重绘需回复一张原图，并在本条消息中附上一张蒙版。")
    source = await resolve_source(event, store, quoted_only=masked)
    if not masked:
        return source, None
    try:
        async with asyncio.timeout(30):
            attachment = attached[0]
            local = await attachment.get_file() if isinstance(attachment, File) else await attachment.convert_to_file_path()
            path = Path(local)
    except Exception as exc:
        raise ValueError("未能读取蒙版，请重新附图。") from exc
    try:
        mask = await asyncio.to_thread(prepare_mask, path, str(event.message_obj.message_id), source)
    except OSError as exc:
        raise ValueError("无法读取蒙版文件，请重新上传。") from exc
    return source, mask


def scoped_output(store, identifiers, origin, sender):
    parent = None
    # The standard result caption contains both the run and image IDs of the same output.
    explicit_asset = False
    for identifier in dict.fromkeys(identifiers):
        lookup = store.get_by_asset if identifier.startswith("img_") else store.get
        row = lookup(identifier)
        if (not row or row["origin"] != origin
                or row["sender"] != sender or row["status"] != "succeeded"):
            raise ValueError("当前会话没有这张可用的原图。")
        if parent and (parent["run_id"] != row["run_id"] or
                       (explicit_asset and identifier.startswith("img_") and parent["asset_id"] != row["asset_id"])):
            raise ValueError("找到了不同的图片编号，请指定一张原图。")
        if not explicit_asset:
            parent = row
        explicit_asset = explicit_asset or identifier.startswith("img_")
    return parent


async def resolve_reroll_parent(event, store):
    parts = event.get_messages()
    replies = [part for part in parts if isinstance(part, Reply)]
    if len(replies) != 1 or any(isinstance(part, (ChatImage, File)) for part in parts):
        raise ValueError("请直接回复本会话中带记录编号的成图消息。")
    reply = replies[0]
    chain = reply.chain or []
    images = [part for part in chain if isinstance(part, (ChatImage, File))]
    if len(images) > 1:
        raise ValueError("被回复的消息里有多张图，请指定一张已存成图。")
    caption = "\n".join(part.text for part in chain if isinstance(part, Plain)) or reply.message_str or ""
    ids = IMAGE_ID.findall(caption)
    bot = str(reply.sender_id) == event.get_self_id() or (event.get_platform_name() == "webchat" and reply.sender_id == "bot")
    if ids and (bot or not images):
        return await asyncio.to_thread(scoped_output, store, ids, event.unified_msg_origin, event.get_sender_id())
    if images:
        source = await resolve_source(event, store, quoted_only=True, operation="reroll", match_output=True)
        if source.parent_run_id:
            return await asyncio.to_thread(store.get, source.parent_run_id)
    raise ValueError("未找到这张图在本会话的生成记录，请回复带记录编号的成图消息。")


async def resolve_reference_pair(event, store):
    parts = event.get_messages()
    replies = [part for part in parts if isinstance(part, Reply)]
    attached = [part for part in parts if isinstance(part, (File, ChatImage))]
    if len(replies) != 1 or len(attached) != 1:
        raise ValueError("双图参考需要回复一张角色图，并在本条消息中附上一张画风图。")
    character = await resolve_source(event, store, components=replies, operation="character",
                                     quoted_only=True, match_output=True)
    style = await resolve_source(event, store, components=attached, operation="style", match_output=True)
    return {"character": character, "style": style}


async def resolve_source(event, store, *, quoted_only=False, operation="edit", components=None,
                         match_output=False) -> EditSource:
    if components is None:
        components = event.get_messages()
    replies = [part for part in components if isinstance(part, Reply)]
    if len(replies) > 1:
        raise ValueError("请只回复一条图片消息。")
    reply = replies[0] if replies else None
    if (reply and operation in (*DIRECTOR_OPERATIONS, "upscale", "cutout", "shaft-preview", "style", "character")
            and any(isinstance(p, (File, ChatImage)) for p in components)):
        raise ValueError("请只选择一张原图：回复已有图片，或在新消息中单独附图。")
    parts = (reply.chain or []) if reply else components
    image_types = (ChatImage, File) if operation in ("style", "character", "reroll") else (ChatImage,)
    images = [part for part in parts if isinstance(part, image_types)]
    message_id = str(reply.id) if reply else str(event.message_obj.message_id)
    parent = None
    bot_caption = False
    if reply:
        caption = "\n".join(part.text for part in parts if isinstance(part, Plain))
        caption = caption or reply.message_str or ""
        bot_caption = str(reply.sender_id) == event.get_self_id() or (
            event.get_platform_name() == "webchat" and reply.sender_id == "bot"
        )
        identifiers = IMAGE_ID.findall(caption) if bot_caption or not images else []
        if not images and not identifiers:
            if quoted_only:
                if operation == "character":
                    raise ValueError("未取得被回复的角色图，请重新回复含角色图或图片编号的消息。")
                raise ValueError("未能取得被回复的原图，请重新引用含原图或图片编号的消息，再附上蒙版。")
            images = [part for part in components if isinstance(part, ChatImage)]
            identifiers = [] if images else IMAGE_ID.findall(event.get_message_str())
            message_id = str(event.message_obj.message_id) if images else ""
            bot_caption = False
    else:
        identifiers = [] if images else IMAGE_ID.findall(event.get_message_str())

    if len(images) > 1:
        raise ValueError("消息中有多张图片，请单独发送要修改的那一张，或用它的图片编号。")
    if identifiers and any(key.startswith("src_") for key in identifiers):
        if len(set(identifiers)) != 1:
            raise ValueError("请指定一张原图。")
        stored = await asyncio.to_thread(
            store.find_input, identifiers[0], event.unified_msg_origin, event.get_sender_id(),
        )
        if stored is None:
            raise ValueError("当前会话没有这张可用的原图。")
        path = store.images / stored["filename"]
        source = await asyncio.to_thread(prepare_source, path, stored["message_id"], None, operation)
        if source.sha256 != stored["sha256"]:
            raise ValueError("原图与存档哈希不符，请检查本地存档。")
        return source
    if identifiers:
        parent = await asyncio.to_thread(scoped_output, store, identifiers, event.unified_msg_origin, event.get_sender_id())
        path = store.image_path(parent["run_id"], parent["asset_id"])
        if not reply:
            message_id = ""
    elif images:
        try:
            async with asyncio.timeout(30):
                image = images[0]
                local = await image.get_file() if isinstance(image, File) else await image.convert_to_file_path()
                path = Path(local)
        except Exception as exc:
            raise ValueError("未能读取聊天附件，请重新附图或使用原图编号。") from exc
    else:
        raise ValueError("未取得原图。请回复一张图、重新附图，或在对应命令后填写本会话的图片编号。")
    source = await asyncio.to_thread(prepare_source, path, message_id, parent, operation)
    if (bot_caption or match_output) and not identifiers:
        # Reattached files can carry the original pixels but no record ID.
        matches = await asyncio.to_thread(
            store.find_outputs, source.sha256, event.unified_msg_origin, event.get_sender_id()
        )
        if len(matches) > 1 and bot_caption:
            raise ValueError("该图片对应多条生成记录，请用原记录编号指定。")
        if len(matches) == 1:
            output = matches[0]
            source.asset_id = output["asset_id"]
            source.parent_run_id = output["run_id"]
            source.filename = store.image_path(output["run_id"], output["asset_id"]).name
    return source
