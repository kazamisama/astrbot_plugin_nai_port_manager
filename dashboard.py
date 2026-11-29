from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from astrbot.api.web import error_response, file_response, json_response, request
from astrbot.core.workspace import API_KEY_USERNAME_PREFIX

from .gallery import register_gallery, thumbnail
from .novelai import single_reference
from .template_web import register_templates
from .templates import recipe_of, sampling_of, template_reference

if TYPE_CHECKING:
    from astrbot.api.star import Context

    from .storage import RecordStore


SUMMARY_FIELDS = ("run_id", "status", "delivery", "created_at", "asset_id")
DETAIL_FIELDS = (*SUMMARY_FIELDS, "origin", "sender", "message_id", "sha256", "error", "payload")


def register_dashboard(
    context: Context, store: RecordStore, admin_username: str, library=None
) -> Callable[[], None]:
    prefix = "/astrbot_plugin_nai_port_manager/runs"

    def check_access():
        username = request.username
        if not username or username.startswith(API_KEY_USERNAME_PREFIX):
            return error_response("请使用 AstrBot Dashboard 账户登录。", status_code=403)
        allowed_username = admin_username or context.get_config().get("dashboard", {}).get("username")
        if username != allowed_username:
            return error_response("请使用实例管理员或插件配置指定的 Dashboard 账户。", status_code=403)
        return None

    def run_page(limit, offset, visuals):
        rows = store.list_run_cards(limit + 1, offset)
        items = []
        for row in rows[:limit]:
            item = {key: row[key] for key in SUMMARY_FIELDS}
            if visuals:
                item.update(action=row["action"], prompt=row["prompt"], thumbnail=thumbnail(store.images, row))
            items.append(item)
        return {"items": items, "has_more": len(rows) > limit}

    async def list_runs():
        if denied := check_access():
            return denied
        try:
            limit = int(request.query.get("limit", "20"))
            offset = int(request.query.get("offset", "0"))
        except ValueError:
            return error_response("分页参数须为整数。")
        if not (1 <= limit <= 100 and 0 <= offset < 2**63):
            return error_response("每页可查询 1 至 100 条记录，偏移量须为有效的非负整数。")

        visuals = request.query.get("visuals") == "1"
        return json_response(await asyncio.to_thread(run_page, limit, offset, visuals))

    async def get_run():
        if denied := check_access():
            return denied
        run_id = request.query.get("run_id", "").strip()
        if not run_id:
            return error_response("请输入记录编号。")
        row = await asyncio.to_thread(store.get, run_id)
        if row is None:
            return error_response("找不到这个编号的生成记录。", status_code=404)
        record = {key: row[key] for key in DETAIL_FIELDS}
        record["previous_run_id"] = row["previous_run_id"]
        source = await asyncio.to_thread(store.get_source, run_id)
        record["source"] = None if source is None else {
            key: source[key] for key in ("asset_id", "parent_run_id", "message_id", "sha256", "mime_type")
        }
        reference = single_reference(record["payload"])
        if source and reference and reference["asset_id"] == source["asset_id"]:
            mode = reference["description"]
            if mode == "style":
                record["source"]["role"] = "style"
            else:
                record["source"].update(role="character", same_outfit=mode == "character_mainoutfit")
        params = record["payload"].get("parameters", {})
        if len(params.get("director_reference_images", [])) == 2:
            refs = await asyncio.to_thread(store.get_references, run_id)
            for ref in refs:
                ref.pop("filename")
                index = 0 if ref["role"] == "character" else 1
                ref["strength"] = params["director_reference_strength_values"][index]
                if ref["role"] == "character":
                    caption = params["director_reference_descriptions"][index]["caption"]
                    ref["same_outfit"] = caption["base_caption"] == "character_mainoutfit"
            record["references"] = refs
        mask = await asyncio.to_thread(store.get_mask, run_id)
        record["mask"] = None if mask is None else {
            key: mask[key] for key in ("asset_id", "message_id", "sha256", "mime_type")
        }
        if row["payload"].get("action") == "upscale":
            record["geometry"] = await asyncio.to_thread(store.upscale_geometry, run_id)
        if row["payload"].get("action") == "bg-removal":
            record["outputs"] = await asyncio.to_thread(store.outputs, run_id)
        trace = await asyncio.to_thread(store.run_template, run_id)
        if trace:
            body = trace.pop("body")
            trace["recipe"] = recipe_of(body) | sampling_of(body)
            trace["reference"] = template_reference(body)
            trace["can_open"] = bool(library and library.owner == f"{row['origin'].partition(':')[0]}:{row['sender']}")
            record["template"] = trace
        return json_response({"record": record})

    async def download_input(lookup, label):
        if denied := check_access():
            return denied
        asset = await asyncio.to_thread(lookup, request.query.get("run_id", "").strip())
        if asset is None:
            return error_response(f"这条记录没有关联{label}。", status_code=404)
        path = store.images / asset["filename"]
        if not path.is_file():
            return error_response(f"{label}文件已不在存储目录中。", status_code=404)
        return file_response(path, filename=asset["asset_id"] + path.suffix,
                             content_type=asset["mime_type"])

    async def download_source():
        return await download_input(store.get_source, "原图")

    async def download_mask():
        return await download_input(store.get_mask, "蒙版")

    context.register_web_api(prefix, list_runs, ["GET"], "分页查看生成记录")
    context.register_web_api(f"{prefix}/detail", get_run, ["GET"], "按编号查看生成详情")

    context.register_web_api(f"{prefix}/source", download_source, ["GET"], "下载本次改图的原图")

    context.register_web_api(f"{prefix}/mask", download_mask, ["GET"], "下载本次局部重绘的蒙版")

    gallery_handlers = register_gallery(context, store, check_access)
    template_handlers = register_templates(context, library, check_access) if library is not None else ()

    def unregister() -> None:
        # A reload may already have replaced these handlers with a new instance.
        context.registered_web_apis[:] = [
            item for item in context.registered_web_apis if item[1] not in (list_runs, get_run, download_source, download_mask, *gallery_handlers, *template_handlers)
        ]

    return unregister
