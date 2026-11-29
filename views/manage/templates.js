window.setupNaiTemplates = function setupTemplates(bridge) {
  const ui = (id) => document.getElementById("tpl-" + id);
  let rows = [];
  let current = null;
  let originalSeed = null;
  let selection = 0;
  let listTicket = 0;

  function status(message) { ui("status").textContent = message; }
  function showVariables() {
    const old = values();
    const keys = new Set();
    for (const field of ["prompt", "negative"]) {
      for (const match of ui(field).value.matchAll(/(\\)?\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}/g)) {
        if (!match[1]) keys.add(match[2]);
      }
    }
    const fields = [...keys].map((key) => {
      const label = document.createElement("label");
      label.textContent = "示例变量 · " + key;
      const input = document.createElement("input");
      input.dataset.key = key;
      input.value = Object.hasOwn(old, key) ? old[key] : "";
      label.append(input);
      return label;
    });
    ui("variables").replaceChildren(...fields);
    ui("rendered").hidden = true;
  }
  function values() {
    return Object.fromEntries([...ui("variables").querySelectorAll("input")].map(x => [x.dataset.key, x.value]));
  }
  function recipe() {
    const [width, height] = ui("size").value.split("x").map(Number);
    const ref = current.reference;
    const options = {};
    if (ref?.role === "dual") {
      options.character_strength = Number(ui("strength").value);
      options.style_strength = Number(ui("style-strength").value);
    } else if (ref) {
      options.reference_strength = Number(ui("strength").value);
    }
    if (ref?.role === "character" || ref?.role === "dual") options.same_outfit = ui("same-outfit").checked;
    return {...options,
      prompt: ui("prompt").value, negative_prompt: ui("negative").value,
      model: ui("model").value, width, height, steps: Number(ui("steps").value),
      scale: Number(ui("scale").value), seed: ui("seed").value === "" ? null : Number(ui("seed").value)};
  }
  function body() {
    return {name: ui("name").value, expected_version: current.version,
      source_run_id: current.source_run_id, recipe: recipe()};
  }
  function fill(row, latest, archived) {
    current = row;
    const r = row.recipe;
    ui("title").textContent = row.version ? row.name + " · v" + row.version : "新建模板";
    ui("form").hidden = false;
    ui("name").value = row.name || "";
    ui("name").readOnly = Boolean(row.version);
    ui("prompt").value = r.prompt;
    ui("negative").value = r.negative_prompt;
    ui("model").value = r.model;
    ui("model").disabled = Boolean(row.reference);
    ui("reference").hidden = !row.reference;
    ui("strength").required = Boolean(row.reference);
    const dual = row.reference?.role === "dual";
    const primary = dual ? row.reference.character : row.reference;
    const character = primary?.role === "character";
    ui("strength").value = primary?.strength ?? "";
    ui("strength-label").textContent = dual ? "角色强度" : "参考强度";
    ui("style-field").hidden = !dual;
    ui("style-strength").required = dual;
    ui("style-strength").value = dual ? row.reference.style.strength : "";
    ui("style-id").textContent = dual ? "画风参考图 " + row.reference.style.asset_id : "";
    ui("outfit-field").hidden = !character;
    ui("same-outfit").checked = character && primary.same_outfit;
    const label = character ? "角色参考图 " : "画风参考图 ";
    ui("reference-id").textContent = primary ? label + primary.asset_id : "";
    ui("size").value = r.width + "x" + r.height;
    ui("steps").value = r.steps;
    ui("sampling").textContent = "采样器 " + row.sampling.sampler + " · 噪声调度 " + row.sampling.noise_schedule;
    ui("scale").value = r.scale;
    ui("seed").value = r.seed ?? "";
    originalSeed = row.original_seed ?? null;
    ui("use-seed").hidden = originalSeed === null;
    const readOnly = Boolean(archived || row.version < latest);
    ui("fields").disabled = readOnly;
    ui("save").hidden = readOnly;
    ui("save").textContent = row.version ? "保存新版本" : "保存模板";
    ui("archive").hidden = !row.version || readOnly;
    ui("version").hidden = !row.version;
    ui("version").replaceChildren(...Array.from({length: latest}, (_, i) =>
      new Option("v" + (latest-i), String(latest-i), false, latest-i === row.version)));
    ui("variables").replaceChildren();
    ui("diff").hidden = true;
    showVariables();
    status(archived ? "已归档" : row.source_run_id ? "来源记录 " + row.source_run_id : "");
  }
  async function refresh() {
    const token = ++listTicket;
    try {
      const data = await bridge.apiGet("templates/list", {});
      if (token !== listTicket) return;
      rows = data.items;
      ui("list").replaceChildren(...rows.map(row => {
        const li = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "record";
        button.textContent = row.name + " · v" + row.version + (row.archived ? " · 已归档" : "");
        button.onclick = () => open(row.name);
        li.append(button);
        return li;
      }));
      ui("list-status").textContent = rows.length ? "" : "暂无模板。";
    } catch (err) { ui("list-status").textContent = err.message || "模板读取失败。"; }
  }
  async function open(name, version = 0) {
    const token = ++selection;
    try {
      const row = await bridge.apiGet("templates/get", {name, version});
      if (token !== selection) return;
      fill(row, row.latest_version, row.archived);
      if (row.version > 1) {
        const prior = await bridge.apiGet("templates/get", {name, version: row.version-1});
        if (token !== selection) return;
        const changes = Object.keys(row.recipe).filter(k => row.recipe[k] !== prior.recipe[k]);
        ui("diff-text").textContent = changes.map(k => k + "\n" + (prior.recipe[k] ?? "随机") +
          " → " + (row.recipe[k] ?? "随机")).join("\n\n") || "参数相同。";
        ui("diff").hidden = false;
      }
    } catch (err) { if (token === selection) status(err.message || "模板读取失败。"); }
  }
  async function draft(runId = "") {
    const token = ++selection;
    try {
      const result = await bridge.apiGet("templates/draft", {source_run_id: runId});
      if (token === selection) fill({...result, source_run_id: runId, version: 0}, 0, false);
    } catch (err) { if (token === selection) status(err.message || "无法读取模板草稿。"); }
  }
  ui("new").onclick = () => draft();
  ui("refresh").onclick = refresh;
  ui("version").onchange = () => open(current.name, Number(ui("version").value));
  ui("subject").onclick = () => {
    const prompt = ui("prompt");
    const chosen = prompt.value.slice(prompt.selectionStart, prompt.selectionEnd);
    if (!chosen) { status("请先在正向提示词中选中要替换的主体描述。"); return; }
    prompt.setRangeText("{{subject}}", prompt.selectionStart, prompt.selectionEnd, "end");
    showVariables();
    ui("variables").querySelector('[data-key="subject"]').value = chosen;
  };
  ui("use-seed").onclick = () => { ui("seed").value = originalSeed; ui("rendered").hidden = true; };
  ui("form").oninput = () => { ui("rendered").hidden = true; };
  ui("prompt").oninput = ui("negative").oninput = showVariables;
  ui("preview").onclick = async () => {
    const token = selection;
    try {
      const result = await bridge.apiPost("templates/preview", {...body(), variables: values()});
      if (token !== selection) return;
      ui("rendered").textContent = JSON.stringify({...result.recipe, ...result.sampling}, null, 2);
      ui("rendered").hidden = false;
      status("预览已展开。");
    } catch (err) { if (token === selection) status(err.message || "预览失败。"); }
  };
  ui("form").onsubmit = async (event) => {
    event.preventDefault();
    const token = selection;
    ui("save").disabled = true;
    try {
      const saved = await bridge.apiPost("templates/save", body());
      await refresh();
      if (token === selection) await open(saved.name, saved.version);
    } catch (err) { if (token === selection) status(err.message || "保存失败。"); }
    finally { ui("save").disabled = false; }
  };
  ui("archive").onclick = async () => {
    const row = current;
    try {
      await bridge.apiPost("templates/archive", {name: row.name, expected_version: row.version});
      await refresh();
      if (current === row) await open(row.name);
    } catch (err) { status(err.message || "归档失败。"); }
  };
  return {refresh, draft, open};
};
