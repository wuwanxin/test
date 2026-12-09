const get = id => document.getElementById(id);
const choices = {
  model: {name: "生成 3D 资产", library: "角色资产", sampleTitle: "示例角色", stages: {
    recognition: "识别宠物", segmentation: "照片预处理", reconstruction: "模型生成", refinement: "体型精修",
    compatibility: "网格兼容检查", rigging: "关节定位", skinning: "蒙皮", fur: "毛发适配", export: "角色导出",
    web_groom: "网页毛发"
  }},
  video: {name: "生成视频", library: "视频资产", sampleTitle: "示例视频", stages: {
    preparation: "照片预处理", video: "视频生成", encoding: "视频导出"
  }}
};
const labels = {queued: "排队中", running: "进行中", completed: "已完成", failed: "失败", skipped: "已跳过"};
const samples = {corgi: "柯基", longhair: "长毛条纹猫"};
const modelProgress = {
  "照片预处理": ["recognition", "segmentation"],
  "建模与绑骨": ["reconstruction", "refinement", "compatibility", "rigging", "skinning"],
  "适配毛发": ["fur", "web_groom"],
  "导出角色": ["export"]
};
const states = Object.fromEntries(Object.keys(choices).map(key => [key, {panel: "library", sample: "corgi"}]));
let mode = "model";
let modelPage = "generate";
let history = [];
let viewer;
let mediaKey;
let revision = 0;
let showBones = false;
let showGroom = true;
let photoUrl;
let submitting = false;
const video = get("video");
const modelPoster = get("model-poster");
const motionSelect = get("motion-select");
const form = get("generate-form");
const photo = get("photo");
const breed = form.elements.breed;
const viewerUrl = new URL("./viewer.js", import.meta.url);
viewerUrl.search = new URL(import.meta.url).search;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function api(path, init) {
  const response = await fetch(path, init);
  if (!response.ok) {
    const {detail} = await response.json().catch(() => ({}));
    throw new Error(typeof detail === "string" ? detail : "请求失败，请稍后重试。");
  }
  return response.json();
}

function selectedJob() {
  return history.find(job => job.id === states[mode].job);
}

function setError(message) {
  get("submit-error").textContent = message || "";
  get("submit-error").hidden = !message;
}

function renderProgress(job) {
  get("job-state").textContent = job ? labels[job.status] : "待提交";
  const stepRow = (label, status, progress) => {
    const step = node("li", null, "step");
    step.dataset.state = status === "completed" ? "done" : status === "running" ? "active" : status || "";
    const dot = node("span", status === "completed" ? "✓" : status === "skipped" ? "–" : "", "dot");
    dot.setAttribute("aria-hidden", "true");
    step.append(dot, node("span", label, "step-name"), node("span",
      progress ? progress.step + "/" + progress.total : labels[status] || "等待", "step-note"));
    return step;
  };
  const details = Object.entries(choices[mode].stages).map(([id, label]) => {
    const status = job?.stages?.[id]?.status;
    return stepRow(label, status, id === "video" && status === "running" ? job.progress : null);
  });
  const grouped = mode === "model";
  get("progress-details").hidden = !grouped;
  get("stage-list").replaceChildren(...(grouped ? details : []));
  const summary = grouped ? Object.entries(modelProgress).map(([label, ids]) => {
    const statuses = ids.map(id => job?.stages?.[id]?.status);
    const complete = statuses.every(status => status === "completed" || status === "skipped");
    const status = statuses.includes("failed") ? "failed" : complete ? "completed" :
      statuses.includes("running") || statuses.includes("completed") ? "running" : undefined;
    return stepRow(label, status);
  }) : details;
  get("progress-summary").replaceChildren(...summary);
}

function renderHistory() {
  const records = history.filter(job => job.mode === mode);
  const completed = records.filter(job => job.status === "completed");
  const tasks = records.filter(job => job.status !== "completed");
  const isVideo = mode === "video";
  get("history-title").textContent = isVideo ? "我的视频" : "我的资产";
  get("history-empty").textContent = isVideo ? "生成后的视频会显示在这里。" : "生成后的 3D 角色会显示在这里。";
  get("history-empty").hidden = completed.length > 0;
  get("completed-assets").hidden = completed.length === 0;
  get("active-title").hidden = tasks.length === 0;
  get("jobs").hidden = tasks.length === 0;
  const entry = job => {
    const button = node("button", null, "job-row");
    const timestamp = new Date(job.created).toLocaleString([], {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit"});
    button.type = "button";
    button.setAttribute("aria-pressed", String(job.id === states[mode].job));
    const caption = node("span", timestamp);
    if (job.status === "completed" && job.files.photo) {
      const thumbnail = node("img", null, "history-photo");
      thumbnail.alt = "";
      thumbnail.loading = "lazy";
      thumbnail.src = job.files.photo;
      button.append(thumbnail, caption);
    } else {
      button.append(caption, node("span", labels[job.status], "muted"));
    }
    button.addEventListener("click", () => {
      Object.assign(states[mode], {job: job.id, input: null});
      setError("");
      renderPhoto();
      render();
    });
    return button;
  };
  get("completed-assets").replaceChildren(...completed.map(entry));
  get("jobs").replaceChildren(...tasks.map(entry));
}

function renderGallery() {
  const state = states[mode];
  for (const button of get("samples").children) {
    button.setAttribute("aria-pressed", String(!state.job && state.sample === button.dataset.sample));
    const image = button.querySelector("img");
    const source = "/samples/" + button.dataset.sample + "/" + mode + "-poster";
    if (image.getAttribute("src") !== source) image.src = source;
  }
}

function renderProperties(job) {
  const sample = !job && states[mode].sample;
  const entries = mode === "model"
    ? [["角色格式", "GLB"], ["骨架", "SMAL"], ["毛束文件", "Alembic（资产包）"]]
    : [["文件格式", "MP4"], ["生成模型", "Wan 2.2"]];
  const list = node("dl");
  for (const [label, value] of entries) list.append(node("dt", label), node("dd", value));
  const title = sample ? samples[sample] + "示例" : job?.status === "completed" ? "生成结果" : "暂无可用结果";
  get("properties").replaceChildren(node("h3", title), ...((sample || job?.status === "completed") ? [list] : []));
}

function setScene(message, overPoster = false) {
  get("empty-message").textContent = message;
  get("empty").hidden = !message;
  get("empty").classList.toggle("empty-over-poster", overPoster);
}

function setPlaybackLabel(state) {
  get("play").textContent = {rest: "播放", playing: "暂停", paused: "继续播放"}[state];
  get("pose-label").textContent = {rest: "站姿", playing: "跑步中", paused: "已暂停"}[state];
  get("rest-pose").disabled = state === "rest";
}

function setRunPreset(label, available = false) {
  const option = get("run-option");
  option.hidden = !available;
  option.textContent = available ? label : "";
  get("motion-placeholder").textContent = available ? "选择动作" : label;
  motionSelect.disabled = !available;
  motionSelect.value = available ? "run" : "";
  get("play").disabled = !available;
}

async function renderMedia(job) {
  const sample = !job && states[mode].sample;
  const files = job?.files || {};
  const modelUrl = files.model || (sample && mode === "model" ? "/samples/" + sample + "/model" : "");
  const groomUrl = files.groom || (sample && mode === "model" ? "/samples/" + sample + "/groom" : "");
  const videoUrl = files.video || (sample && mode === "video" ? "/samples/" + sample + "/video" : "");
  const label = sample ? samples[sample] + "示例" : job ? (labels[job.status] || "") : "";
  get("scene-status").textContent = label;
  const download = get("download");
  const downloadUrl = mode === "model" ? files.bundle || modelUrl : videoUrl;
  download.hidden = !downloadUrl;
  if (downloadUrl) {
    download.href = downloadUrl;
    download.download = mode === "video" ? "pet.mp4" : files.bundle ? "character-assets.zip" : "character.glb";
    download.textContent = mode === "video" ? "下载 MP4" : files.bundle ? "下载角色资产包" : "下载示例 GLB";
  }
  const key = mode + ":" + (modelUrl || videoUrl || job?.status || "") + ":" + groomUrl + ":" + (job?.run_motion || "");
  if (mediaKey === key) return;
  mediaKey = key;
  const current = ++revision;
  video.pause();
  get("pose-label").hidden = true;
  setPlaybackLabel("rest");
  get("groom").hidden = true;
  setRunPreset(modelUrl ? "正在准备动作…" : "等待角色");
  get("groom-label").textContent = groomUrl ? "加载中" : modelUrl ? "暂无毛发" : "等待角色";
  get("reset-view").hidden = true;
  get("viewer-help").textContent = "";
  get("viewport").hidden = true;
  modelPoster.hidden = true;
  video.hidden = true;
  get("skeleton").disabled = true;
  if (videoUrl) {
    setScene("");
    video.src = videoUrl;
    video.hidden = false;
    return;
  }
  if (!modelUrl) {
    setScene(job?.message || (job?.status === "queued" ? "正在等待 GPU。" : job ? "正在处理照片与角色资产。" : "选择一个示例，或上传照片开始生成。"));
    return;
  }
  if (sample) {
    modelPoster.src = "/samples/" + sample + "/model-poster";
    modelPoster.alt = samples[sample] + "示例模型预览";
    modelPoster.hidden = false;
  }
  setScene("正在加载 3D 模型…", Boolean(sample));
  try {
    if (!viewer) {
      const {ModelViewer} = await import(viewerUrl.href);
      if (current !== revision) return;
      viewer = new ModelViewer(get("viewport"));
    }
    const result = await viewer.load(modelUrl);
    if (!result || current !== revision) return;
    setScene("");
    modelPoster.hidden = true;
    get("viewport").hidden = false;
    viewer.resizeFrame();
    viewer.reset();
    viewer.showSkeleton(showBones);
    get("skeleton").disabled = !result.skeleton;
    get("pose-label").hidden = false;
    const run = (job?.run_motion?.includes("/cat/") || sample === "longhair") ? "猫类跑步" : "犬类跑步";
    if (result.animated || !job?.run_motion) setRunPreset(result.animated ? run : "暂无匹配动作", result.animated);
    get("reset-view").hidden = false;
    get("viewer-help").textContent = "拖动旋转 · 滚动缩放";
    if (job?.run_motion && !result.animated) {
      viewer.loadRunPreset(job.run_motion).then(loaded => {
        if (current === revision && loaded) setRunPreset(run, true);
      }).catch(error => {
        if (current === revision) setRunPreset("动作暂不可用");
        console.warn(error);
      });
    }
    if (groomUrl) {
      try {
        const loaded = await viewer.loadGroom(groomUrl, showGroom);
        if (current === revision && loaded) {
          get("groom").hidden = false;
          get("groom-label").textContent = "已加载";
        }
      } catch (error) {
        if (current === revision) get("groom-label").textContent = "毛发暂不可用";
        console.warn(error);
      }
    }
  } catch (error) {
    if (current !== revision) return;
    console.error(error);
    setRunPreset("角色预览不可用");
    setScene("当前浏览器无法预览 3D 模型，可以下载后查看。", Boolean(sample));
  }
}

function render() {
  const config = choices[mode];
  const state = states[mode];
  const job = selectedJob();
  const isVideo = mode === "video";
  const showGeneration = isVideo || modelPage === "generate";
  for (const button of document.querySelectorAll("[data-mode]")) button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  for (const button of document.querySelectorAll("[data-page]")) button.setAttribute("aria-pressed", String(button.dataset.page === modelPage));
  get("video-settings-title").hidden = !isVideo;
  get("generate").textContent = submitting ? "正在提交…" : isVideo ? config.name : "开始生成";
  get("generate").disabled = submitting;
  form.hidden = !showGeneration;
  get("groom-settings").hidden = isVideo || modelPage !== "groom";
  get("animation-controls").hidden = isVideo || modelPage !== "animation";
  get("breed-field").hidden = isVideo;
  get("prompt-field").hidden = !isVideo;
  get("model-pages").hidden = isVideo;
  get("model-views").hidden = isVideo;
  get("video-title").hidden = !isVideo;
  get("library-label").textContent = config.library;
  get("samples-heading").textContent = config.sampleTitle;
  const showProperties = state.panel === "properties";
  get("properties-toggle").textContent = showProperties ? "返回" : "属性";
  get("properties-toggle").setAttribute("aria-expanded", String(showProperties));
  get("library").hidden = showProperties;
  get("properties").hidden = !showProperties;
  get("use-sample").hidden = !state.sample || Boolean(state.job) || Boolean(state.input);
  get("breed-selection").textContent = breed.value ? breed.selectedOptions[0].textContent : "";
  renderProgress(job);
  renderGallery();
  renderHistory();
  renderProperties(job);
  renderMedia(job);
}

function renderPhoto() {
  const state = states[mode];
  const saved = selectedJob()?.files.photo;
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = state.input ? URL.createObjectURL(state.input) : null;
  const source = photoUrl || saved || (state.sample ? "/samples/" + state.sample + "/" + mode + "-photo" : "");
  const image = get("input-photo");
  if (source) image.src = source;
  else image.removeAttribute("src");
  image.hidden = !source;
  get("upload-title").textContent = source ? "更换照片" : "选择或拖入照片";
  get("photo-name").textContent = state.input?.name || (saved ? "已提交的宠物照片" :
    state.sample ? samples[state.sample] + "示例照片" : "JPG、PNG、WebP · 最大 10 MB");
}

function takePhoto(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || !file.size || file.size > 10485760) {
    setError("请选择 10 MB 以内的 JPG、PNG 或 WebP 照片。");
    return;
  }
  states[mode].input = file;
  setError("");
  renderPhoto();
  render();
}

for (const [id, label] of Object.entries(samples)) {
  const button = node("button", null, "asset-tile");
  button.type = "button";
  button.dataset.sample = id;
  const preview = node("img");
  preview.alt = "";
  button.append(preview, node("span", label));
  button.addEventListener("click", () => {
    Object.assign(states[mode], {sample: id, job: null, input: null});
    setError("");
    renderPhoto();
    render();
  });
  get("samples").append(button);
}

for (const button of document.querySelectorAll("[data-page]")) button.addEventListener("click", () => {
  if (button.dataset.page === "groom" && modelPage !== "groom") {
    viewer?.restoreStance();
    setPlaybackLabel("rest");
  }
  modelPage = button.dataset.page;
  render();
});
for (const button of document.querySelectorAll("[data-mode]")) button.addEventListener("click", () => {
  mode = button.dataset.mode;
  setError("");
  renderPhoto();
  render();
});
get("properties-toggle").addEventListener("click", () => {
  const state = states[mode];
  state.panel = state.panel === "properties" ? "library" : "properties";
  render();
});
get("skeleton").addEventListener("click", () => {
  showBones = !showBones;
  get("skeleton").setAttribute("aria-pressed", String(showBones));
  viewer?.showSkeleton(showBones);
});
motionSelect.addEventListener("change", () => {
  if (!motionSelect.value) {
    viewer?.restoreStance();
    setPlaybackLabel("rest");
  }
  get("play").disabled = !motionSelect.value;
});
get("play").addEventListener("click", () => {
  setPlaybackLabel(viewer.togglePlayback() ? "playing" : "paused");
});
get("rest-pose").addEventListener("click", () => {
  viewer.restoreStance();
  setPlaybackLabel("rest");
});
get("groom").addEventListener("click", () => {
  showGroom = !showGroom;
  get("groom").setAttribute("aria-pressed", String(showGroom));
  viewer?.showGroom(showGroom);
});
get("reset-view").addEventListener("click", () => viewer?.reset());
breed.addEventListener("change", render);
photo.addEventListener("change", () => { takePhoto(photo.files[0]); photo.value = ""; });
get("drop-zone").addEventListener("dragover", event => event.preventDefault());
get("drop-zone").addEventListener("drop", event => { event.preventDefault(); takePhoto(event.dataTransfer.files[0]); });
get("use-sample").addEventListener("click", async () => {
  const activeMode = mode;
  const state = states[mode];
  const sample = state.sample;
  try {
    const result = await fetch("/samples/" + sample + "/" + activeMode + "-photo");
    if (!result.ok) throw new Error("示例照片暂不可用。");
    const source = new File([await result.blob()], samples[sample] + ".jpg", {type: "image/jpeg"});
    if (activeMode === mode && state.sample === sample && !state.input) takePhoto(source);
  } catch (error) { if (activeMode === mode) setError(error.message); }
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  const activeMode = mode;
  const state = states[mode];
  if (!state.input) {
    setError("请上传照片，或选择「用示例照片生成」。");
    return;
  }
  const body = new FormData(form);
  body.set("mode", activeMode);
  body.set("photo", state.input);
  setError("");
  submitting = true;
  render();
  try {
    const job = await api("/api/jobs", {method: "POST", body});
    history.unshift(job);
    state.job = job.id;
    state.input = null;
    state.panel = "library";
    renderPhoto();
  } catch (error) {
    if (activeMode === mode) setError(error.message);
  } finally {
    submitting = false;
    render();
  }
});

async function refresh() {
  try {
    const jobs = await api("/api/jobs");
    if (JSON.stringify(jobs) !== JSON.stringify(history)) {
      history = jobs;
      render();
    }
  } catch (error) {
    console.warn(error);
  } finally {
    window.setTimeout(refresh, 2200);
  }
}

renderPhoto();
render();
refresh();
