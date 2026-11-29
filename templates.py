"""Versioned text-to-image recipes. Templates only expand named text slots."""

import re
import secrets
from copy import deepcopy

from .edit_image import archived_reference_assets, restore_references
from .novelai import MODEL, V5_MODEL, build_payload, reference_inputs


SLOT = re.compile(r"(\\)?\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}")
SIZES = {(832, 1216), (1216, 832), (1024, 1024)}


def template_name(name):
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise ValueError("模板名称须为 1 至 80 个字符。")
    return name.strip()


def template_reference(payload):
    refs = reference_inputs(payload)
    metadata = {}
    for role, ref in refs.items():
        item = {"asset_id": ref["asset_id"], "strength": ref["strength"]}
        if role == "character":
            item.update(role=role, same_outfit=ref["description"] == "character_mainoutfit")
        metadata[role] = item
    if len(metadata) == 2:
        return {"role": "dual", **metadata}
    return next(iter(metadata.values()), None)


def recipe_of(payload):
    p = payload["parameters"]
    recipe = {"model": payload["model"], "prompt": payload["input"], "negative_prompt": p["negative_prompt"],
              **{key: p[key] for key in ("width", "height", "steps", "scale", "seed")}}
    refs = reference_inputs(payload)
    if len(refs) == 2:
        recipe.update(character_strength=refs["character"]["strength"], style_strength=refs["style"]["strength"])
    elif refs:
        recipe["reference_strength"] = next(iter(refs.values()))["strength"]
    if "character" in refs:
        recipe["same_outfit"] = refs["character"]["description"] == "character_mainoutfit"
    return recipe


def sampling_of(payload):
    return {key: payload["parameters"][key] for key in ("sampler", "noise_schedule", "cfg_rescale")}


def _set_prompts(body, prompt, negative):
    p = body["parameters"]
    body["input"] = p["v4_prompt"]["caption"]["base_caption"] = prompt
    p["negative_prompt"] = p["v4_negative_prompt"]["caption"]["base_caption"] = negative


def slots(recipe):
    return list(dict.fromkeys(match[2] for key in ("prompt", "negative_prompt")
                              for match in SLOT.finditer(recipe[key]) if not match[1]))


def compile_recipe(base, edits):
    """Keep the server-side sampling snapshot, while allowing only known editable fields."""
    has_reference = bool(base["parameters"].get("director_reference_images"))
    spec = recipe_of(base)
    if not isinstance(edits, dict) or edits.keys() - spec.keys():
        raise ValueError("模板参数含未知字段。")
    spec.update(edits)
    if has_reference:
        strength_keys = ("character_strength", "style_strength") if "style_strength" in spec else ("reference_strength",)
        if strength_keys[0] not in spec or spec["model"] != V5_MODEL:
            raise ValueError("参考图模板仅支持 V5 的角色、画风或角色加画风参考。")
        if "same_outfit" in spec and type(spec["same_outfit"]) is not bool:
            raise ValueError("是否优先保留同款服装须为布尔值。")
        for key in strength_keys:
            strength = spec[key]
            if type(strength) not in (int, float) or not 0 <= strength <= 5:
                raise ValueError("参考强度须为 0 到 5。")
    if spec["model"] not in (MODEL, V5_MODEL):
        raise ValueError("请选择支持的文生图模型。")
    if not isinstance(spec["prompt"], str) or not spec["prompt"].strip() or not isinstance(spec["negative_prompt"], str):
        raise ValueError("请填写正向提示词；负向提示词可以留空。")
    w, h, steps, scale, seed = (spec[k] for k in ("width", "height", "steps", "scale", "seed"))
    if type(w) is not int or type(h) is not int or (w, h) not in SIZES:
        raise ValueError("请选择 832×1216、1216×832 或 1024×1024。")
    if type(steps) is not int or not 1 <= steps <= 50:
        raise ValueError("步数须为 1 至 50 的整数。")
    if type(scale) not in (int, float) or not 0 < scale <= 30:
        raise ValueError("提示词引导值须大于 0 且不超过 30。")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("固定种子须为 0 至 4294967295 的整数；留空表示随机。")
    if base["model"] == spec["model"]:
        body = deepcopy(base)
    else:
        body = build_payload(spec["prompt"], spec["negative_prompt"], spec["model"], w, h, steps, seed)
    p = body["parameters"]
    if has_reference:
        p["director_reference_strength_values"] = [float(spec[key]) for key in strength_keys]
        if "same_outfit" in spec:
            mode = "character_mainoutfit" if spec["same_outfit"] else "character"
            p["director_reference_descriptions"][0]["caption"]["base_caption"] = mode
    p.update(width=w, height=h, steps=steps, scale=scale, seed=seed)
    _set_prompts(body, spec["prompt"], spec["negative_prompt"])
    return body


def render_template(base, variables, overrides, *, generate=False):
    body = compile_recipe(base, overrides)
    recipe = recipe_of(body)
    required = slots(recipe)
    if not isinstance(variables, dict) or not all(isinstance(v, str) for v in variables.values()):
        raise ValueError("模板变量须为名称与文本值组成的对象。")
    missing = [k for k in required if not variables.get(k, "").strip()]
    if missing:
        raise ValueError("请补充模板变量：" + "、".join(missing))
    extra = variables.keys() - set(required)
    if extra:
        raise ValueError("模板没有这些变量：" + "、".join(sorted(extra)))

    def replace(match):
        return match[0][1:] if match[1] else variables[match[2]]

    _set_prompts(body, SLOT.sub(replace, recipe["prompt"]), SLOT.sub(replace, recipe["negative_prompt"]))
    if generate and recipe["seed"] is None:
        body["parameters"]["seed"] = secrets.randbits(32)
    return body


class TemplateLibrary:
    def __init__(self, store, owner, defaults):
        self.store = store
        self.owner = owner
        self.defaults = defaults

    def record_base(self, run_id, origin=None):
        row = self.store.get(run_id)
        if (not row or not self.owner or (origin is not None and row["origin"] != origin)
                or f"{row['origin'].partition(':')[0]}:{row['sender']}" != self.owner):
            raise ValueError("未找到可用的来源记录。")
        if row["status"] != "succeeded" or row["payload"].get("action") != "generate":
            raise ValueError("请选择成功的文生图记录另存模板。")
        if row["payload"]["parameters"].get("director_reference_images"):
            archived_reference_assets(self.store, row["payload"], run_id)
        return row["payload"]

    @staticmethod
    def draft_from_payload(payload):
        recipe = recipe_of(payload)
        seed = recipe["seed"]
        recipe["seed"] = None
        # Preserve existing NAI double-brace emphasis when a real prompt becomes a recipe.
        for key in ("prompt", "negative_prompt"):
            recipe[key] = SLOT.sub(lambda m: "\\" + m[0], recipe[key])
        return {"recipe": recipe, "original_seed": seed, "sampling": sampling_of(payload),
                "reference": template_reference(payload)}

    def draft(self, run_id=None, origin=None):
        if not run_id:
            return self.draft_from_payload(self.defaults)
        return self.draft_from_payload(self.record_base(run_id, origin))

    def get(self, name, version=0):
        if type(version) is not int or not 0 <= version < 2**63:
            raise ValueError("版本须为正整数，0 表示最新版。")
        row = self.store.template_version(self.owner, template_name(name), version)
        if row is None:
            raise ValueError("未找到此模板或指定版本。")
        return row

    def prepare(self, name, version, variables, overrides, single_scene=False, *, origin):
        row = self.get(name, version)
        if row["archived"]:
            raise ValueError("此模板已归档。")
        if single_scene:
            keys = slots(recipe_of(row["body"]))
            if len(keys) != 1:
                raise ValueError("这条用法适用于单变量模板；其他模板请用 /nai_tpl 并按变量名提供参数。")
            scene, *flags = re.split(r"(?:^|\s+)--(style-strength|seed)(?=\s|$)", variables)
            variables = {keys[0]: scene.strip()}
            overrides = dict(overrides)
            try:
                for key, value in zip(flags[::2], flags[1::2]):
                    if key == "seed":
                        overrides["seed"] = int(value)
                    else:
                        overrides["style_strength"] = float(value)
            except ValueError:
                raise ValueError("参数示例：--style-strength 0.5 --seed 2062678756。") from None
        payload = render_template(row["body"], variables, overrides, generate=True)
        references = {}
        if payload["parameters"].get("director_reference_images"):
            source_run = self.store.get(row["source_run_id"])
            if not source_run or source_run["origin"] != origin:
                raise ValueError("请在参考图的来源会话使用此模板。")
            references = restore_references(self.store, payload, row["source_run_id"])
        trace = {key: row[key] for key in ("owner", "name", "version")}
        trace.update(variables=variables, overrides=overrides)
        return payload, trace, references

    def editor_base(self, name, expected, source_run_id, origin=None):
        if type(expected) is not int or not 0 <= expected < 2**63:
            raise ValueError("编辑版本无效。")
        if expected:
            old = self.get(name, expected)
            return old["body"], old["source_run_id"]
        if source_run_id:
            raw = self.record_base(source_run_id, origin)
            return compile_recipe(raw, self.draft_from_payload(raw)["recipe"]), source_run_id
        return self.defaults, None

    def save(self, name, expected, source_run_id, edits, origin=None):
        name = template_name(name)
        base, source_run_id = self.editor_base(name, expected, source_run_id, origin)
        body = compile_recipe(base, edits)
        return self.store.save_template(self.owner, name, expected, body, source_run_id)


def public_version(row):
    recipe = recipe_of(row["body"])
    return {**{key: row[key] for key in ("name", "version", "latest_version", "archived", "source_run_id", "created_at")},
            "recipe": recipe, "variables": slots(recipe),
            "sampling": sampling_of(row["body"]), "reference": template_reference(row["body"])}
