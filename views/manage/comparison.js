function naiParameterDifferences(before, after) {
  const labels = {
    action: "操作", model: "模型", input: "正向提示词", seed: "种子", steps: "采样步数",
    negative_prompt: "负向提示词", sampler: "采样器", noise_schedule: "噪声调度",
    width: "宽度", height: "高度", scale: "提示词引导值", image: "输入图片", mask: "蒙版",
  };
  const rows = [];

  function label(path) {
    const [group, field, index] = path;
    if (group === "parameters" && field === "director_reference_strength_values" && path.length === 3) {
      const modes = [before, after].map(payload =>
        payload.parameters?.director_reference_descriptions?.[index]?.caption?.base_caption);
      const roles = modes.map(mode => {
        if (mode === "character" || mode === "character_mainoutfit") return "角色";
        if (mode === "style") return "画风";
        return mode;
      }).filter(Boolean);
      if (roles.length && roles.every(role => role === roles[0]) && ["角色", "画风"].includes(roles[0])) {
        return roles[0] + "参考强度";
      }
      return "第 " + (Number(index) + 1) + " 张参考图强度";
    }
    const simpleKey = group === "parameters" && path.length === 2 ? field : path.length === 1 ? group : "";
    return labels[simpleKey] ?? path.join(".").replace(/\.(\d+)(?=\.|$)/g, "[$1]");
  }

  function display(value, path) {
    if (value === undefined) return "未设置";
    if (value === "") return '""';
    if (path[1] === "director_reference_strength_values" && Number.isInteger(value)) return value.toFixed(1);
    return typeof value === "string" ? value : JSON.stringify(value);
  }

  function visit(left, right, path) {
    if (left === right) return;
    const leftObject = left !== null && typeof left === "object";
    const rightObject = right !== null && typeof right === "object";
    if (leftObject && rightObject && Array.isArray(left) === Array.isArray(right)) {
      const keys = new Set([...Object.keys(left), ...Object.keys(right)]);
      for (const key of keys) visit(left[key], right[key], [...path, key]);
      return;
    }
    const key = path.join(".");
    // These captions mirror top-level prompts on ordinary V4.5/V5 requests.
    if (key === "parameters.v4_prompt.caption.base_caption" && left === before.input && right === after.input) return;
    if (key === "parameters.v4_negative_prompt.caption.base_caption" &&
        left === before.parameters?.negative_prompt && right === after.parameters?.negative_prompt) return;
    rows.push({label: label(path), path: key, before: display(left, path), after: display(right, path)});
  }

  // The cutout record also stores local provenance outside the submitted request.
  function requestFields(payload) {
    if (payload.action !== "img2img" || !payload.protected_cutout) return payload;
    const fields = {...payload};
    delete fields.protected_cutout;
    return fields;
  }
  visit(requestFields(before), requestFields(after), []);
  return rows;
}

window.setupNaiComparison = function setupComparison(bridge) {
  const el = id => document.getElementById("compare-" + id);
  const dialog = el("dialog");
  const body = el("table").tBodies[0];
  let current = null;
  let request = 0;

  function status(message, error = false) {
    el("status").textContent = message;
    el("status").classList.toggle("error", error);
  }

  async function compare() {
    const id = el("id").value.trim();
    const ticket = ++request;
    const selected = current;
    el("result").hidden = true;
    if (!id) { status("请输入对照记录编号。", true); return; }
    status("正在读取对照记录和图片…");
    try {
      const {record: other} = await bridge.apiGet("runs/detail", {run_id: id});
      if (ticket !== request || !dialog.open) return;
      if (other.status !== "succeeded" || !other.asset_id) throw new Error("对照记录还没有可比较的生成图片。");
      const previews = await Promise.all([other, selected].map(record =>
        bridge.apiGet("gallery/preview", {asset_id: record.asset_id})));
      if (ticket !== request || !dialog.open) return;
      const images = [el("left"), el("right")];
      images.forEach((img, i) => { img.src = previews[i].preview.url; });
      await Promise.all(images.map(img => img.decode()));
      if (ticket !== request || !dialog.open) return;
      let label = "对照图";
      if (other.run_id === selected.template?.source_run_id) label = "模板来源图";
      if (other.run_id === selected.previous_run_id) label = "上一张";
      el("left-title").textContent = label;
      el("left-id").textContent = other.run_id;
      el("right-id").textContent = selected.run_id;
      const differences = naiParameterDifferences(other.payload, selected.payload);
      body.replaceChildren();
      for (const diff of differences) {
        const row = body.insertRow();
        const heading = document.createElement("th");
        heading.scope = "row";
        heading.textContent = diff.label;
        heading.title = diff.path;
        row.append(heading);
        row.insertCell().textContent = diff.before;
        row.insertCell().textContent = diff.after;
      }
      el("table").hidden = !differences.length;
      el("equal").hidden = Boolean(differences.length);
      el("result").hidden = false;
      status("");
    } catch (err) {
      if (ticket === request && dialog.open) status(err.message || "无法读取对照记录或图片。", true);
    }
  }

  function open(id) {
    el("id").value = id;
    el("result").hidden = true;
    status("");
    dialog.showModal();
    if (id) compare();
    else el("id").focus();
  }

  el("previous").onclick = () => open(current.previous_run_id);
  el("source").onclick = () => open(current.template.source_run_id);
  el("other").onclick = () => open("");
  el("close").onclick = () => dialog.close();
  el("form").onsubmit = event => { event.preventDefault(); compare(); };
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    ++request;
    for (const side of ["left", "right"]) el(side).removeAttribute("src");
  });

  return record => {
    ++request;
    if (dialog.open) dialog.close();
    current = record;
    el("actions").hidden = record?.status !== "succeeded" || !record.asset_id;
    el("previous").hidden = !record?.previous_run_id;
    el("source").hidden = !record?.template?.source_run_id;
  };
};
