const ui = (id) => document.getElementById(id);
const bridge = window.AstrBotPluginView;
const pageSize = 12;
const generation = {
  pending: "待完成", succeeded: "已生成", failed: "生成失败",
  unknown: "结果未知", storage_failed: "存档失败",
};
const delivery = { pending: "待投递", sent: "已投递", failed: "投递失败" };
let page = 0;
let selection = "";
let detailRequest = 0;
let templateActions;
let gallery;
const operations = {
  generate: "文生图", img2img: "图生图", infill: "蒙版局部重绘", upscale: "放大",
  "bg-removal": "去背景", lineart: "提取线稿", sketch: "草稿", colorize: "上色",
  emotion: "表情修改", declutter: "清理杂物", "shaft-preview": "离线伞杆预览",
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text != null) node.textContent = text;
  return node;
}
let selectComparisonRecord;

function setStatus(id, message, error = false) {
  const node = ui(id);
  node.textContent = message;
  node.classList.toggle("error", error);
}

function showTime(value) {
  const timestamp = new Date(value);
  return Number.isNaN(timestamp.valueOf()) ? value : timestamp.toLocaleString("zh-CN", { hour12: false });
}

function markSelection() {
  for (const button of ui("records").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.id === selection));
  }
}

function recordRow(row) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "record";
  button.dataset.id = row.run_id;
  const thumbnail = element("span", "record-thumb");
  if (row.thumbnail) {
    const img = element("img", "");
    img.alt = "";
    img.src = row.thumbnail.url;
    thumbnail.append(img);
  } else {
    thumbnail.textContent = row.asset_id ? "无预览" : "无成图";
  }
  const copy = element("span", "record-copy");
  const action = operations[row.action] || "生成记录";
  const summary = element("strong", "record-summary", row.prompt || action);
  const meta = element("span", "record-meta");
  const state = element("span", "run-state", generation[row.status] || row.status);
  state.dataset.status = row.status;
  meta.append(element("time", "", showTime(row.created_at)), state);
  if (row.delivery === "failed") meta.append(element("span", "error", delivery.failed));
  copy.append(summary, meta);
  button.title = row.run_id;
  button.append(thumbnail, copy);
  button.addEventListener("click", () => loadDetail(row.run_id));
  const item = document.createElement("li");
  item.append(button);
  return item;
}

async function loadList(target) {
  const activeDetail = detailRequest;
  const movingPage = target !== page;
  ui("refresh").disabled = true;
  ui("pagination").hidden = true;
  ui("records").replaceChildren();
  setStatus("list-status", "正在读取记录…");
  try {
    const result = await bridge.apiGet("runs", { limit: pageSize, offset: target * pageSize, visuals: "1" });
    page = target;
    ui("records").replaceChildren(...result.items.map(recordRow));
    markSelection();
    if (result.items.length && activeDetail === detailRequest && (!selection || movingPage)) {
      loadDetail(result.items[0].run_id, false);
    }
    setStatus("list-status", result.items.length ? "" : "本页没有生成记录。");
    ui("previous").disabled = page === 0;
    ui("next").disabled = !result.has_more;
    ui("page-number").textContent = `第 ${page + 1} 页`;
    ui("pagination").hidden = page === 0 && !result.has_more;
  } catch (error) {
    setStatus("list-status", error.message || "读取记录失败。", true);
  } finally {
    ui("refresh").disabled = false;
  }
}

function downloadButton(asset, route, query, label, ticket) {
  const extension = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "下载" + label;
  button.onclick = async () => {
    try {
      await bridge.download(route, query, asset.asset_id + "." + extension[asset.mime_type]);
    } catch (error) {
      if (ticket === detailRequest) setStatus("detail-status", error.message || "下载失败。", true);
    }
  };
  return button;
}

function imageButton(assetId, label, kind, runId, ticket, large = false) {
  const item = {asset_id: assetId, kind, run_id: runId, label};
  const button = element("button", large ? "result-preview" : "input-preview");
  button.type = "button";
  button.setAttribute("aria-label", "预览" + label);
  const progress = element("span", "preview-placeholder", "读取图片…");
  button.append(progress);
  button.onclick = () => gallery.show(item);
  bridge.apiGet("gallery/preview", {asset_id: assetId}).then(({preview}) => {
    if (detailRequest !== ticket) return;
    const img = element("img", "");
    img.alt = label;
    img.src = preview.url;
    button.replaceChildren(img);
    if (large) button.append(element("span", "image-size", preview.width + " × " + preview.height));
  }).catch(() => {
    if (detailRequest === ticket) progress.textContent = "预览不可用";
  });
  return button;
}

function renderMedia(record, label, ticket) {
  const hero = ui("result-image");
  hero.replaceChildren();
  hero.hidden = !record.asset_id;
  if (record.asset_id) {
    hero.append(imageButton(record.asset_id, "生成结果", record.payload.action, record.run_id, ticket, true));
  }
  const inputs = ui("input-cards");
  inputs.replaceChildren();
  function addInput(asset, role, strength, sameOutfit) {
    const card = element("div", "input-card");
    const preview = imageButton(asset.asset_id, role, role === "蒙版" ? "mask" : "source",
      asset.parent_run_id || record.run_id, ticket);
    card.append(preview, element("strong", "input-label", role));
    const settings = [];
    if (strength != null) settings.push("强度 " + strength);
    if (sameOutfit != null) settings.push(sameOutfit ? "同款服装" : "服装不限");
    if (settings.length) card.append(element("small", "", settings.join(" · ")));
    if (asset.parent_run_id) {
      const link = element("button", "source-link", "查看来源");
      link.type = "button";
      link.setAttribute("aria-label", "查看" + role + "生成记录");
      link.onclick = () => loadDetail(asset.parent_run_id);
      card.append(link);
    }
    inputs.append(card);
  }
  for (const ref of record.references || []) {
    addInput(ref, ref.role === "character" ? "角色参考图" : "画风参考图", ref.strength, ref.same_outfit);
  }
  if (record.source) {
    const strength = record.payload.parameters?.director_reference_strength_values?.[0];
    addInput(record.source, label, strength, record.source.same_outfit);
  }
  if (record.mask) addInput(record.mask, "蒙版");
  ui("input-section").hidden = !inputs.childElementCount;
}

async function loadDetail(id, focus = true) {
  const ticket = ++detailRequest;
  selection = id;
  selectComparisonRecord(null);
  markSelection();
  ui("detail").hidden = true;
  ui("detail-title").textContent = "记录详情";
  ui("detail-meta").textContent = "";
  if (focus) ui("detail-title").focus({preventScroll: true});
  setStatus("detail-status", "正在读取详情…");
  try {
    const { record } = await bridge.apiGet("runs/detail", { run_id: id });
    if (ticket !== detailRequest) return;
    const params = record.payload.parameters || {};
    const style = record.source?.role === "style";
    const character = record.source?.role === "character";
    const referenceKind = character ? "角色参考" : style ? "画风参考" : "";
    const sourceLabel = referenceKind ? referenceKind + "图" : "原图";
    const references = record.references || [];
    const dual = references.length === 2;
    let operation = operations[record.payload.action] || "生成记录";
    if (params.tag_hint_transparent_background) operation = "指定主体去背景";
    if (referenceKind) operation = referenceKind + "生图";
    if (dual) operation = "双图参考生图";
    ui("detail-title").textContent = operation;
    ui("detail-meta").textContent = [generation[record.status], delivery[record.delivery], showTime(record.created_at)].filter(Boolean).join(" · ");
    renderMedia(record, sourceLabel, ticket);
    const prompt = record.payload.input || record.payload.prompt || "";
    ui("record-prompt").hidden = !prompt;
    ui("prompt-text").textContent = prompt;
    const settings = [];
    if (record.payload.model) settings.push(record.payload.model.replace("nai-diffusion-", "V").replace("-full", " Full"));
    if (params.seed != null) settings.push("种子 " + params.seed);
    if (record.template) settings.push(record.template.name + " · v" + record.template.version);
    ui("record-settings").replaceChildren(...settings.map(value => element("span", "", value)));
    ui("record-error").textContent = record.error || "";
    ui("record-error").hidden = !record.error;
    ui("technical").open = false;
    const fields = [
      ["记录编号", record.run_id], ["操作", operation],
      ["生成状态", generation[record.status] ?? record.status],
      ["消息投递", delivery[record.delivery] ?? record.delivery], ["创建时间", showTime(record.created_at)],
      ["图片编号", record.asset_id], ["文件 SHA-256", record.sha256], ["来源会话", record.origin],
      ["发送者", record.sender], ["消息编号", record.message_id],
    ];
    if (record.previous_run_id) fields.push(["上一张记录", record.previous_run_id]);
    if (referenceKind || dual) {
      const params = record.payload.parameters;
      fields.push(["模型", record.payload.model], ["提示词", record.payload.input], ["种子", params.seed]);
      if (referenceKind) fields.push(["参考强度", params.director_reference_strength_values[0]]);
    }
    if (character) fields.push(["优先保留同款服装", record.source.same_outfit ? "开启" : "关闭"]);
    if (record.geometry) {
      const g = record.geometry;
      fields.push(["放大前", g.input_width + " × " + g.input_height]);
      if (g.output_width) {
        const x = +(g.output_width / g.input_width).toFixed(3);
        const y = +(g.output_height / g.input_height).toFixed(3);
        fields.push(["放大后", g.output_width + " × " + g.output_height],
          ["实际倍率", x === y ? x + "×" : "宽 " + x + "×，高 " + y + "×"]);
      }
    }
    if (record.source) {
      const source = record.source;
      fields.push([sourceLabel + "编号", source.asset_id], [sourceLabel + " SHA-256", source.sha256]);
      if (source.message_id) fields.push([sourceLabel + "来源消息", source.message_id]);
    }
    const actions = ui("source-actions");
    actions.replaceChildren();
    for (const ref of references) {
      const label = ref.role === "character" ? "角色参考图" : "画风参考图";
      fields.push([label + "编号", ref.asset_id], [label + "强度", ref.strength], [label + " SHA-256", ref.sha256]);
      if (ref.role === "character") fields.push(["优先保留同款服装", ref.same_outfit ? "开启" : "关闭"]);
    }
    if (record.status === "succeeded" && record.payload.action === "generate" && (!record.payload.parameters?.director_reference_images?.length || referenceKind || dual)) {
      const save = document.createElement("button");
      save.type = "button";
      save.textContent = "另存为模板";
      save.onclick = () => templateActions.draft(record.run_id);
      actions.append(save);
    }
    if (record.payload.protected_cutout) {
      const reference = record.payload.protected_cutout;
      fields.push(["保护人物的抠图编号", reference.asset_id]);
      const follow = document.createElement("button");
      follow.type = "button";
      follow.textContent = "查看人物抠图记录";
      follow.onclick = () => loadDetail(reference.run_id);
      actions.append(follow);
    }
    if (record.template) {
      const t = record.template;
      fields.push(["模板版本", t.name + " · v" + t.version],
        ["当次变量", JSON.stringify(t.variables)], ["本次覆盖", JSON.stringify(t.overrides)]);
      const view = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "查看当时模板";
      const snapshot = document.createElement("pre");
      snapshot.textContent = JSON.stringify(t.recipe, null, 2);
      view.append(summary, snapshot);
      actions.append(view);
      if (t.can_open) {
        const open = document.createElement("button");
        open.type = "button";
        open.textContent = "打开模板 v" + t.version;
        open.onclick = () => templateActions.open(t.name, t.version);
        actions.append(open);
      }
    }
    if (record.source) {
      actions.append(downloadButton(record.source, "runs/source", { run_id: id }, sourceLabel, ticket));
    }
    if (record.mask) {
      fields.push(["蒙版编号", record.mask.asset_id], ["蒙版 SHA-256", record.mask.sha256],
        ["蒙版来源消息", record.mask.message_id]);
      actions.append(downloadButton(record.mask, "runs/mask", { run_id: id }, "蒙版", ticket));
    }
    if (record.error) fields.push(["错误说明", record.error]);
    if (record.outputs?.length) {
      const roles = {masked: "原画抠图", generated: "重建", blend: "混合"};
      for (const output of record.outputs) {
        fields.push([roles[output.role] + "编号", output.asset_id]);
        const download = document.createElement("button");
        download.type = "button";
        download.textContent = "下载" + roles[output.role] + " PNG";
        download.onclick = async () => {
          try {
            await bridge.download("gallery/download", {asset_id: output.asset_id}, output.asset_id + ".png");
          } catch (error) {
            if (ticket === detailRequest) setStatus("detail-status", error.message || "下载失败。", true);
          }
        };
        actions.append(download);
      }
    }
    const facts = document.createDocumentFragment();
    for (const [label, value] of fields) {
      const name = document.createElement("dt");
      name.textContent = label;
      const description = document.createElement("dd");
      description.textContent = value ?? "—";
      facts.append(name, description);
    }
    ui("facts").replaceChildren(facts);
    ui("payload").textContent = JSON.stringify(record.payload, null, 2);
    setStatus("detail-status", "");
    selectComparisonRecord(record);
    ui("detail").hidden = false;
  } catch (error) {
    if (ticket === detailRequest) setStatus("detail-status", error.message || "读取详情失败。", true);
  }
}

async function start() {
  if (!bridge) {
    ui("refresh").disabled = true;
    ui("lookup").querySelector("button").disabled = true;
    setStatus("list-status", "请在 AstrBot Dashboard 的插件详情中打开此页。", true);
    return;
  }
  await bridge.ready();
  selectComparisonRecord = window.setupNaiComparison(bridge);
  function switchView(selected) {
    for (const name of ["records", "gallery", "templates"]) {
      ui(name + "-view").hidden = name !== selected;
      ui(name + "-tab").setAttribute("aria-pressed", String(name === selected));
    }
    ui("lookup").hidden = selected !== "records";
    ui("page-heading").textContent = ui(selected + "-tab").textContent;
  }
  gallery = window.setupNaiGallery(bridge, (id) => { switchView("records"); loadDetail(id); });
  const templates = window.setupNaiTemplates(bridge);
  templateActions = {
    draft(id) { switchView("templates"); templates.refresh(); templates.draft(id); },
    open(name, version) { switchView("templates"); templates.refresh(); templates.open(name, version); },
  };
  ui("templates-tab").onclick = () => { switchView("templates"); templates.refresh(); };
  ui("gallery-tab").onclick = () => { switchView("gallery"); gallery.load(); };
  ui("records-tab").onclick = () => switchView("records");
  ui("lookup").addEventListener("submit", (event) => {
    event.preventDefault();
    const id = ui("run-id").value.trim();
    if (id) loadDetail(id);
  });
  ui("refresh").addEventListener("click", () => loadList(page));
  ui("previous").addEventListener("click", () => loadList(page - 1));
  ui("next").addEventListener("click", () => loadList(page + 1));
  await loadList(0);
}

start();
