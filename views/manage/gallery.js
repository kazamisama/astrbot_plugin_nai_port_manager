window.setupNaiGallery = function setupGallery(bridge, openRecord) {
  const el = (id) => document.getElementById(id);
  const labels = {generate: "文生图", img2img: "图生图", infill: "局部重绘", upscale: "放大", "bg-removal": "去背景", lineart: "线稿", sketch: "草稿", colorize: "上色", emotion: "表情修改", declutter: "清理杂物", "shaft-preview": "离线伞杆预览", source: "上传原图", mask: "蒙版"};
  const variantNames = {masked: "原画抠图", generated: "重建", blend: "混合"};
  function kindLabel(item) {
    return item.label || (item.variant ? labels[item.kind] + " · " + variantNames[item.variant] : labels[item.kind]);
  }
  const dialog = el("image-dialog");
  let page = 0;
  let ticket = 0;
  let selected = null;
  let extension = "";

  function goToRun(id) {
    dialog.close();
    openRecord(id);
  }

  async function show(item) {
    selected = item;
    extension = "";
    el("image-id").value = item.asset_id;
    el("image-preview").hidden = true;
    el("image-preview").classList.toggle("alpha-preview", ["bg-removal", "shaft-preview"].includes(item.kind));
    el("image-download").disabled = true;
    el("image-info").textContent = kindLabel(item);
    el("image-status").textContent = "正在读取预览…";
    el("image-derived").replaceChildren();
    dialog.showModal();
    try {
      const data = await bridge.apiGet("gallery/preview", {asset_id: item.asset_id});
      if (selected !== item) return;
      extension = data.extension;
      el("image-preview").src = data.preview.url;
      el("image-preview").hidden = false;
      el("image-download").disabled = false;
      el("image-info").textContent = kindLabel(item) + " · " + data.preview.width + " × " + data.preview.height;
      for (const runId of data.derived) {
        const link = document.createElement("button");
        link.type = "button";
        link.textContent = "派生记录 " + runId;
        link.onclick = () => goToRun(runId);
        el("image-derived").append(link);
      }
      el("image-status").textContent = "";
    } catch (err) {
      if (selected === item) el("image-status").textContent = err.message || "预览失败。";
    }
  }

  function tile(item) {
    const button = document.createElement("button");
    button.className = "gallery-tile";
    button.type = "button";
    if (item.thumbnail) {
      const img = document.createElement("img");
      img.src = item.thumbnail.url;
      img.alt = "";
      if (["bg-removal", "shaft-preview"].includes(item.kind)) img.className = "alpha-preview";
      button.append(img);
    }
    const label = document.createElement("strong");
    label.textContent = kindLabel(item);
    const meta = document.createElement("small");
    meta.textContent = new Date(item.created_at).toLocaleString("zh-CN");
    button.append(label, meta);
    button.setAttribute("aria-label", kindLabel(item) + " " + item.asset_id);
    button.onclick = () => show(item);
    return button;
  }

  async function load(target = 0) {
    const current = ++ticket;
    el("gallery-status").textContent = "正在读取图片…";
    el("gallery-pages").hidden = true;
    el("gallery-grid").replaceChildren();
    try {
      const data = await bridge.apiGet("gallery/list", {
        kind: el("gallery-kind").value, day: el("gallery-day").value, offset: target * 12,
      });
      if (ticket !== current) return;
      page = target;
      el("gallery-grid").replaceChildren(...data.items.map(tile));
      el("gallery-status").textContent = data.items.length ? "" : "没有符合条件的图片。";
      el("gallery-prev").disabled = page === 0;
      el("gallery-next").disabled = !data.has_more;
      el("gallery-pages").hidden = !page && !data.has_more;
      el("gallery-page").textContent = "第 " + (page + 1) + " 页";
    } catch (err) {
      if (ticket === current) el("gallery-status").textContent = err.message || "图库读取失败。";
    }
  }

  dialog.onclose = () => { selected = null; el("image-preview").removeAttribute("src"); };
  el("image-close").onclick = () => dialog.close();
  el("image-record").onclick = () => goToRun(selected.run_id);
  el("image-copy").onclick = async () => {
    el("image-id").select();
    try {
      await navigator.clipboard.writeText(el("image-id").value);
      el("image-status").textContent = "编号已复制。";
    } catch {
      el("image-status").textContent = "编号已选中，可直接复制。";
    }
  };
  el("image-download").onclick = async () => {
    const id = selected.asset_id;
    try { await bridge.download("gallery/download", {asset_id: id}, id + extension); }
    catch (err) { el("image-status").textContent = err.message || "原文件下载失败。"; }
  };
  el("gallery-day").onchange = el("gallery-kind").onchange = () => load();
  el("gallery-refresh").onclick = () => load(page);
  el("gallery-prev").onclick = () => load(page - 1);
  el("gallery-next").onclick = () => load(page + 1);
  return {load, show};
}
