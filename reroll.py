"""Replay an archived NovelAI request, changing only its seed or positive prompt."""

import secrets
from copy import deepcopy

from .edit_image import prepare_mask, prepare_protected_cutout, restore_references, restore_source


def prepare_variation(store, parent, *, prompt=None):
    payload = deepcopy(parent["payload"])
    params = payload.get("parameters", {})
    action = payload.get("action")
    seed = params.get("seed")
    if action not in ("generate", "img2img", "infill") or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("这条记录没有可复用的生成种子。请回复一张带种子的生成结果。")
    if prompt is None:
        # A nonzero offset selects uniformly from all other 32-bit seeds.
        params["seed"] = (seed + 1 + secrets.randbelow(2**32 - 1)) % 2**32
    else:
        payload["input"] = prompt
        if "v4_prompt" in params:
            params["v4_prompt"]["caption"]["base_caption"] = prompt
    run_id = parent["run_id"]
    source = mask = None
    references = {}
    if params.get("director_reference_images"):
        references = restore_references(store, payload, run_id)
        if len(references) == 1:
            _, source = references.popitem()
    if action in ("img2img", "infill"):
        original = store.get_source(run_id)
        if not original or original["asset_id"] != params.get("image"):
            raise ValueError("这条改图记录的原图编号与存档不符。")
        cutout = params.get("tag_hint_transparent_background", False)
        source = restore_source(store, original, "cutout" if cutout else "edit")
        protected = payload.get("protected_cutout")
        if cutout and protected:
            path = store.image_path(protected["run_id"], protected["asset_id"])
            prepare_protected_cutout(source, path, protected["sha256"])
    if action == "infill":
        archived = store.get_mask(run_id)
        if not archived or archived["asset_id"] != params.get("mask"):
            raise ValueError("这条局部重绘记录的蒙版编号与存档不符。")
        mask = prepare_mask(store.images / archived["filename"], archived["message_id"], source)
        if mask.sha256 != archived["sha256"]:
            raise ValueError("蒙版与存档哈希不符，请检查本地存档。")
    return payload, source, mask, references
