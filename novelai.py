"""NovelAI V4.5 Full text-to-image protocol."""

import asyncio
import base64
import json
import re
import zipfile
import zlib
from io import BytesIO
from ipaddress import ip_address
from urllib.parse import urlsplit
from pathlib import PurePosixPath

import aiohttp
from PIL import Image, ImageChops


MODEL = "nai-diffusion-4-5-full"
V5_MODEL = "nai-diffusion-5-full"
UPSCALE_URL = "https://image.novelai.net/ai/upscale"
AUGMENT_URL = "https://image.novelai.net/ai/augment-image"
DIRECTOR_OPERATIONS = ("bg-removal", "lineart", "sketch", "colorize", "emotion", "declutter")
EMOTIONS = {
    "平静": "neutral", "开心": "happy", "难过": "sad", "生气": "angry",
    "害怕": "scared", "惊讶": "surprised", "疲惫": "tired", "兴奋": "excited",
    "紧张": "nervous", "思考": "thinking", "困惑": "confused", "害羞": "shy",
    "厌恶": "disgusted", "得意": "smug", "无聊": "bored", "大笑": "laughing",
    "恼火": "irritated", "情欲": "aroused", "尴尬": "embarrassed", "担忧": "worried",
    "爱慕": "love", "坚定": "determined", "受伤": "hurt", "俏皮": "playful",
}
CUTOUT_ROLES = ("masked", "generated", "blend")
INPAINT_MODEL = "nai-diffusion-4-5-full-inpainting"
GENERATE_URL = "https://image.novelai.net/ai/generate-image"


class GenerationError(Exception):
    def __init__(self, message: str, *, uncertain: bool = False):
        super().__init__(message)
        self.uncertain = uncertain


def relay_base_url(value: str) -> str:
    if not value.strip():
        return ""
    base = value.strip().rstrip("/")
    try:
        url = urlsplit(base)
        host = url.hostname
        port = url.port
        if (url.scheme not in {"http", "https"} or not host or url.username is not None
                or url.password is not None or "?" in base or "#" in base or "\\" in base
                or any(c.isspace() or ord(c) < 32 for c in base) or port == 0):
            raise ValueError
        host = host.rstrip(".").lower()
        if host == "novelai.net" or host.endswith(".novelai.net"):
            raise ValueError
        if url.scheme == "http" and host != "localhost":
            ip = ip_address(host)
            if not (ip.is_loopback or ip.is_private and not (ip.is_unspecified or ip.is_link_local or ip.is_reserved)):
                raise ValueError
    except ValueError:
        raise ValueError("中转地址须为自有 HTTPS 地址或回环、内网 HTTP 地址，例如 http://127.0.0.1:13000/nai。") from None
    return base


def build_payload(
    prompt: str, negative_prompt: str, model: str, width: int, height: int,
    steps: int, seed: int,
) -> dict:
    return {
        "action": "generate",
        "input": prompt,
        "model": model,
        "parameters": {
            "params_version": 4 if model == V5_MODEL else 3,
            "width": width,
            "height": height,
            "steps": steps,
            "seed": seed,
            "n_samples": 1,
            "sampler": "k_euler_ancestral",
            "noise_schedule": "karras",
            "scale": 7.0 if model == V5_MODEL else 5.0,
            "cfg_rescale": 0.0,
            "prefer_brownian": True,
            "image_format": "png",
            "negative_prompt": negative_prompt,
            "v4_prompt": {
                "caption": {"base_caption": prompt, "char_captions": []},
                "use_coords": False,
                "use_order": True,
            },
            "v4_negative_prompt": {
                "caption": {"base_caption": negative_prompt, "char_captions": []},
                "legacy_uc": False,
            },
        },
    }


V5_QUALITY = "very aesthetic, masterpiece, no text"
V5_UNDESIRED = (
    "nsfw, lowres, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, "
    "very displeasing, chromatic aberration, dithering, halftone, screentone, multiple views, logo, "
    "too many watermarks, negative space, blank page"
)


def build_reference_payload(prompt, negative, width, height, steps, seed, reference_id, strength, description,
                            *, style_reference=None):
    inputs = [(reference_id, strength, description)]
    if style_reference is not None:
        style_id, style_strength = style_reference
        inputs.append((style_id, style_strength, "style"))
    captions = []
    for _, _, mode in inputs:
        caption = {"caption": {"base_caption": mode, "char_captions": []}}
        if mode == "style" and style_reference is None:
            caption.update(use_coords=False, use_order=True)
        else:
            caption["legacy_uc"] = False
        captions.append(caption)
    if not prompt.endswith(V5_QUALITY):
        prompt = f"{prompt}, {V5_QUALITY}"
    body = build_payload(prompt, negative or V5_UNDESIRED, V5_MODEL, width, height, steps, seed)
    params = body["parameters"]
    params.update(
        director_reference_images=[asset for asset, _, _ in inputs],
        director_reference_descriptions=captions,
        director_reference_information_extracted=[1.0] * len(inputs),
        director_reference_strength_values=[value for _, value, _ in inputs],
        director_reference_secondary_strength_values=[0.0] * len(inputs),
        tag_hint_qt=1,
    )
    if params["negative_prompt"] == V5_UNDESIRED:
        params["tag_hint_uc_preset"] = 2
    return body


def reference_inputs(payload):
    params = payload.get("parameters", {})
    images = params.get("director_reference_images") or []
    captions = params.get("director_reference_descriptions") or []
    strengths = params.get("director_reference_strength_values") or []
    if payload.get("model") != V5_MODEL or not len(images) == len(captions) == len(strengths):
        return {}
    refs = {}
    for image, caption, strength in zip(images, captions, strengths):
        mode = caption.get("caption", {}).get("base_caption")
        if mode not in ("style", "character", "character_mainoutfit"):
            return {}
        role = "style" if mode == "style" else "character"
        refs[role] = {"description": mode, "asset_id": image, "strength": strength}
    if len(images) == 1 or (len(images) == 2 and list(refs) == ["character", "style"]):
        return refs
    return {}


def single_reference(payload):
    refs = reference_inputs(payload)
    return next(iter(refs.values())) if len(refs) == 1 else None


async def generate_image(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _post_image(GENERATE_URL, token, payload, base_url)


def finish_cutout(png, wire_size, content_box, display_size, protected_png=None):
    try:
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            if image.size != wire_size:
                raise GenerationError("V5 已返回图片，但尺寸与图生图画布不一致。")
            rgba = image.convert("RGBA").crop(content_box)
            if rgba.size != display_size:
                rgba = rgba.resize(display_size, Image.Resampling.LANCZOS)
            if protected_png is not None:
                with Image.open(BytesIO(protected_png), formats=["PNG"]) as protected:
                    layer = protected.convert("RGBA")
                    added = ImageChops.subtract(rgba.getchannel("A"), layer.getchannel("A"))
                    if added.getextrema()[1] < 32:
                        raise GenerationError("V5 未在已保护的人物之外补出可见的新前景。")
                    rgba = Image.alpha_composite(rgba, layer)
            counts = rgba.getchannel("A").histogram()
            pixels = rgba.width * rgba.height
            if counts[0] == 0 or counts[0] == pixels:
                raise GenerationError("V5 已返回图片，但未生成有效的透明前景。")
            clear_fraction = sum(counts[:9]) / pixels
            if clear_fraction < 0.02:
                raise GenerationError(
                    f"V5 返回的图只有 {clear_fraction:.1%} 的区域接近全透明，背景可能仍在，已拦下回图。"
                )
            if protected_png is None and wire_size == display_size and content_box == (0, 0, *wire_size):
                return png
            output = BytesIO()
            rgba.save(output, format="PNG")
            return output.getvalue()
    except (OSError, SyntaxError, ValueError) as exc:
        raise GenerationError("无法解码 V5 返回的透明 PNG。") from exc


async def upscale_image(token: str, payload: dict, input_size: tuple[int, int], *, base_url: str = "") -> bytes:
    png = await _post_image(UPSCALE_URL, token, payload, base_url)
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        if image.width <= input_size[0] or image.height <= input_size[1]:
            raise GenerationError("NovelAI 已响应，但输出宽高没有同时增加。", uncertain=True)
    return png


async def _post_image(endpoint: str, token: str, payload: dict, base_url: str) -> bytes:
    body = await _post_bytes(endpoint, token, payload, "application/json", base_url=base_url)
    return _decode_png(body)


async def extract_line_art(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _director_png(token, payload, "线稿", base_url)


async def sketch_image(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _director_png(token, payload, "草稿", base_url)


async def declutter_image(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _director_png(token, payload, "清理杂物", base_url)


async def colorize_image(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _director_png(token, payload, "上色", base_url)


def emotion_parameters(expression, strength, prompt):
    name = expression.strip().lower() if isinstance(expression, str) else ""
    emotion = EMOTIONS.get(name, name)
    if emotion not in EMOTIONS.values():
        raise ValueError("请选择一种表情：" + "、".join(EMOTIONS) + "。")
    if type(strength) is not int or not 0 <= strength <= 5:
        raise ValueError("表情强度须为 0 到 5 的整数，0 为正常，5 最弱。")
    # Director Tools separates the expression and optional guidance even when guidance is empty.
    return {"prompt": f"{emotion};;{prompt}", "defry": strength}


async def change_emotion(token: str, payload: dict, *, base_url: str = "") -> bytes:
    return await _director_png(token, payload, "表情", base_url)


async def _director_png(token, payload, label, base_url):
    body = await _post_bytes(AUGMENT_URL, token, payload, "application/zip", base_url=base_url)
    return await asyncio.to_thread(_decode_director_png, body, label)


async def remove_background(token, payload, display_size, *, base_url=""):
    body = await _post_bytes(AUGMENT_URL, token, payload, "application/zip", base_url=base_url)
    return await asyncio.to_thread(_decode_cutouts, body, (payload["width"], payload["height"]), display_size)


async def _post_bytes(endpoint: str, token: str, payload: dict, accept: str, *, base_url: str = "") -> bytes:
    if base_url:
        endpoint = base_url + urlsplit(endpoint).path
    headers = {"Authorization": f"Bearer {token}", "Accept": accept}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
            async with session.post(
                endpoint, json=payload, headers=headers, allow_redirects=False,
            ) as response:
                if response.status != 201 and response.status != 200:
                    if base_url and response.status in (401, 503):
                        try:
                            message = (await response.json())["error"]["message"]
                        except (aiohttp.ContentTypeError, ValueError, KeyError, TypeError):
                            message = None
                        if response.status == 401 and message == "Invalid station key.":
                            raise GenerationError("中转 HTTP 401，站内 Key 无效。")
                        if response.status == 503 and message == "Upstream credentials are not configured.":
                            raise GenerationError("中转 HTTP 503，本机尚未配置 NovelAI Token。")
                    raise _http_error(response.status)
                body = await response.read()
    except aiohttp.ClientConnectorError:
        raise GenerationError("无法连接 NovelAI 图像服务。") from None
    except (aiohttp.ClientError, TimeoutError):
        raise GenerationError("等待 NovelAI 响应时连接中断或超时，生成结果未知。", uncertain=True) from None
    except ValueError:
        raise GenerationError("NovelAI 请求配置无效，请检查凭据格式。") from None

    return body


def _http_error(status: int) -> GenerationError:
    messages = {
        400: "请求参数无效",
        401: "账号令牌无效或已失效",
        402: "账号生成额度不足",
        403: "账号没有调用权限",
        422: "模型无法使用本次参数",
        429: "请求频率受限",
    }
    uncertain = status >= 500 or status == 408
    detail = messages.get(status, "上游生成结果未知" if uncertain else "上游拒绝本次请求")
    return GenerationError(f"NovelAI HTTP {status}，{detail}。", uncertain=uncertain)


def _cutout_entries(archive):
    files = [f for f in archive.infolist() if not f.is_dir() and f.filename.lower().endswith(".png")]
    if len(files) != len(CUTOUT_ROLES):
        raise ValueError("expected three PNGs")
    by_role, numbered = {}, []
    for entry in files:
        stem = PurePosixPath(entry.filename).stem.lower()
        tags = re.split(r"[^a-z0-9]+", stem)
        if "mask" in tags or "masked" in tags:
            by_role["masked"] = entry
        elif "generated" in tags:
            by_role["generated"] = entry
        elif "blend" in tags or "blended" in tags:
            by_role["blend"] = entry
        elif index := re.search(r"(\d+)$", stem):
            numbered.append((int(index[1]), entry))
    if set(by_role) == set(CUTOUT_ROLES):
        return by_role
    if len({idx for idx, _ in numbered}) == 3:
        return dict(zip(CUTOUT_ROLES, [entry for _, entry in sorted(numbered)], strict=True))
    raise ValueError("unrecognized cutout entries")


def _read_director_png(archive, entry):
    if entry.file_size > 24 * 1024 * 1024:
        raise ValueError("oversized PNG")
    raw = archive.read(entry)
    if not raw.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
        raise ValueError("missing PNG end chunk")
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("oversized image")
        image.verify()
    return raw


def _decode_director_png(body, label):
    try:
        with zipfile.ZipFile(BytesIO(body)) as archive:
            entry, = (item for item in archive.infolist() if not item.is_dir()
                      and item.filename.startswith("image") and item.filename.lower().endswith(".png"))
            raw = _read_director_png(archive, entry)
            with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                image.load()
            return raw
    except (ValueError, OSError, SyntaxError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error,
            Image.DecompressionBombError) as exc:
        raise GenerationError(f"NovelAI 已响应，但未取得完整的单张{label} PNG。", uncertain=True) from exc


def _decode_cutouts(body, wire_size, display_size):
    try:
        outputs = {}
        with zipfile.ZipFile(BytesIO(body)) as archive:
            for role, entry in _cutout_entries(archive).items():
                raw = _read_director_png(archive, entry)
                with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                    if image.size != wire_size:
                        raise ValueError("unexpected cutout size")
                    rgba = image.convert("RGBA")
                    if wire_size != display_size:
                        rgba = rgba.resize(display_size, Image.Resampling.LANCZOS)
                        output = BytesIO()
                        rgba.save(output, format="PNG")
                        raw = output.getvalue()
                    if role == "masked":
                        low, high = rgba.getchannel("A").getextrema()
                        if low != 0 or high == 0:
                            raise ValueError("no transparent cutout")
                outputs[role] = raw
        return outputs
    except (ValueError, OSError, SyntaxError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error,
            Image.DecompressionBombError) as exc:
        raise GenerationError("NovelAI 已响应，但未取得完整的去背景结果或有效透明前景。", uncertain=True) from exc


def _decode_png(body: bytes) -> bytes:
    try:
        match json.loads(body):
            case {"images": [{"image": str(encoded)}]}:
                png = base64.b64decode(encoded, validate=True)
            case _:
                raise ValueError("expected exactly one image")
        # Pillow verifies chunk CRCs up to IEND, excluding IEND's own CRC.
        if not png.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
            raise ValueError("missing PNG end chunk")
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            image.verify()
        return png
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        raise GenerationError("NovelAI 已响应，未取得完整的单张 PNG 图片。", uncertain=True) from None
