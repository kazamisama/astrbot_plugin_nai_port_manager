import asyncio

from astrbot.api.web import error_response, json_response, request

from .templates import public_version, recipe_of, render_template, sampling_of, template_reference


def register_templates(context, library, check_access):
    def dispatch(action, data):
        owner = library.owner
        name = data.get("name", "")
        if not owner:
            raise ValueError("请先在插件配置中绑定账号持有人的聊天身份。")
        if action == "list":
            return {"items": library.store.list_templates(owner, include_archived=True)}
        if action == "get":
            try:
                version = int(data.get("version", 0))
            except (ValueError, TypeError):
                raise ValueError("版本须为整数。") from None
            return public_version(library.get(name, version))
        run_id = data.get("source_run_id") or None
        if run_id is not None and not isinstance(run_id, str):
            raise ValueError("来源记录编号须为文本。")
        if action == "draft":
            return library.draft(run_id)
        expected = data.get("expected_version", 0)
        edits = data.get("recipe", {})
        if action == "save":
            version = library.save(name, expected, run_id, edits)
            return public_version(library.get(name, version))
        if action == "archive":
            current = library.get(name, expected)
            if expected != current["version"]:
                raise ValueError("请指定当前版本。")
            library.store.archive_template(owner, current["name"], expected)
            return {"archived": True}
        base, _ = library.editor_base(name, expected, run_id)
        expanded = render_template(base, data.get("variables", {}), edits)
        return {"recipe": recipe_of(expanded), "sampling": sampling_of(expanded), "reference": template_reference(expanded)}

    def handler(action, write):
        async def handle():
            if denied := check_access():
                return denied
            data = await request.json(default=None) if write else dict(request.query.items())
            if not isinstance(data, dict):
                return error_response("请求须为 JSON 对象。")
            try:
                result = await asyncio.to_thread(dispatch, action, data)
            except ValueError as exc:
                return error_response(str(exc))
            return json_response(result)
        return handle

    handlers = []
    for action in ("list", "get", "draft", "preview", "save", "archive"):
        write = action in ("preview", "save", "archive")
        handle = handler(action, write)
        context.register_web_api("/astrbot_plugin_nai_port_manager/templates/" + action,
                                 handle, ["POST" if write else "GET"], "模板 " + action)
        handlers.append(handle)
    return handlers
