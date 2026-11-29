import asyncio
import base64
from datetime import date
from functools import lru_cache
from io import BytesIO

from astrbot.api.web import error_response, file_response, json_response, request
from PIL import Image, ImageOps


KINDS = {"", "generate", "img2img", "infill", "upscale", "bg-removal", "lineart", "sketch", "colorize", "emotion", "declutter", "shaft-preview", "source", "mask"}


@lru_cache(maxsize=96)
def _preview(path, checksum, edge):
    # The content hash also invalidates cached previews when an asset changes.
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image)
        width, height = upright.size
        upright.thumbnail((edge, edge))
        buffer = BytesIO()
        upright.convert("RGBA").save(buffer, format="WEBP", quality=80, method=2)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"url": "data:image/webp;base64," + encoded, "width": width, "height": height}


def thumbnail(images, row):
    if not row["filename"]:
        return None
    path = images / row["filename"]
    if not path.is_file():
        return None
    try:
        return _preview(path, row["sha256"], 240)
    except (OSError, Image.DecompressionBombError):
        return None


def register_gallery(context, store, check_access):
    prefix = "/astrbot_plugin_nai_port_manager/gallery"

    def page(kind, day, offset):
        rows = store.list_gallery(kind, day, 13, offset)
        items = []
        for row in rows[:12]:
            item = {key: row[key] for key in ("asset_id", "kind", "run_id", "created_at", "variant")}
            item["thumbnail"] = thumbnail(store.images, row)
            items.append(item)
        return {"items": items, "has_more": len(rows) > 12}

    async def list_images():
        if denied := check_access():
            return denied
        kind = request.query.get("kind", "")
        day = request.query.get("day", "")
        try:
            offset = int(request.query.get("offset", "0"))
            if day:
                day = date.fromisoformat(day).isoformat()
        except ValueError:
            return error_response("日期或分页参数无效。")
        if kind not in KINDS or not 0 <= offset < 2**63:
            return error_response("筛选或分页参数无效。")
        return json_response(await asyncio.to_thread(page, kind, day, offset))

    async def read_asset(download):
        if denied := check_access():
            return denied
        asset = await asyncio.to_thread(store.gallery_asset, request.query.get("asset_id", ""))
        if asset is None:
            return error_response("找不到这个图片编号。", status_code=404)
        path = store.images / asset["filename"]
        if not path.is_file():
            return error_response("本地图片文件不存在。", status_code=404)
        if download:
            return file_response(path, filename=asset["asset_id"] + path.suffix, content_type=asset["mime_type"])
        try:
            preview = await asyncio.to_thread(_preview, path, asset["sha256"], 960)
        except (OSError, Image.DecompressionBombError):
            return error_response("无法读取本地图片。")
        derived = await asyncio.to_thread(store.derived_runs, asset["asset_id"])
        return json_response({"preview": preview, "derived": derived, "extension": path.suffix})

    async def preview_image():
        return await read_asset(False)

    async def download_image():
        return await read_asset(True)

    context.register_web_api(prefix + "/list", list_images, ["GET"], "筛选图库")
    context.register_web_api(prefix + "/preview", preview_image, ["GET"], "查看图片预览和派生记录")
    context.register_web_api(prefix + "/download", download_image, ["GET"], "下载图库原文件")
    return (list_images, preview_image, download_image)
