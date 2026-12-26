// TrafficIntersect-EdgeAI dashboard. Talks to WS /ws/infer and the REST API.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const view = $("view"), ctx = view.getContext("2d");
  const bev = $("bev"), bctx = bev.getContext("2d");
  const img = new Image();

  const state = {
    ws: null, retry: 1000, paused: false, sound: false, last: null, models: null, source: null, config: null,
    alerts: [], filter: "", trails: new Map(), bannerTimer: null, selected: null, connected: false,
  };

  const CLASS_VI = { car: "ô tô", truck: "xe tải", bus: "xe buýt", motorcycle: "xe máy", bicycle: "xe đạp", person: "người", moving: "vật thể" };
  const vi = (c) => CLASS_VI[c] || c;
  const colorFor = (id) => `hsl(${(id * 67) % 360} 85% 58%)`;
  const kmh = (mps) => Math.round(mps * 3.6);
  const fmtTime = (iso) => new Date(iso).toLocaleTimeString("vi-VN", { hour12: false });
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ------------------------------------------------------------ toasts
  function toast(msg, kind = "") {
    const el = document.createElement("div");
    el.className = "toast " + kind;
    el.textContent = msg;
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), 3500);
  }

  async function api(method, path, body) {
    const r = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    return data;
  }

  // ------------------------------------------------------------ theme & sound
  const root = document.documentElement;
  root.dataset.theme = localStorage.getItem("tie.theme") || "auto";
  $("themeBtn").onclick = () => {
    const dark = root.dataset.theme === "dark" || (root.dataset.theme === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
    root.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("tie.theme", root.dataset.theme);
  };
  let audio = null;
  function beep(critical) {
    if (!state.sound) return;
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = critical ? 880 : 660;
    g.gain.setValueAtTime(0.0001, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.15, audio.currentTime + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + (critical ? 0.45 : 0.25));
    o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.5);
  }
  function setSound(on) {
    state.sound = on;
    $("soundBtn").setAttribute("aria-pressed", String(on));
    localStorage.setItem("tie.sound", on ? "1" : "0");
  }
  setSound(localStorage.getItem("tie.sound") === "1");
  $("soundBtn").onclick = () => { setSound(!state.sound); toast(state.sound ? "Đã bật âm thanh cảnh báo" : "Đã tắt âm thanh cảnh báo"); };

  // ------------------------------------------------------------ websocket
  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/infer`);
    state.ws = ws;
    ws.onopen = () => { state.retry = 1000; setConn(true); };
    ws.onclose = () => { setConn(false); setTimeout(connect, state.retry); state.retry = Math.min(state.retry * 2, 10000); };
    ws.onerror = () => ws.close();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "hello") { setModels(msg.models); setSource(msg.source); }
      else if (msg.type === "result") onResult(msg);
    };
  }
  function setConn(on) {
    state.connected = on;
    const el = $("conn");
    el.className = "badge " + (on ? "badge-on" : "badge-off");
    el.querySelector("span").textContent = on ? "Trực tuyến" : "Mất kết nối, đang thử lại…";
  }

  // ------------------------------------------------------------ info
  function backendBadge(el, prefix, info) {
    const b = (info && info.backend) || "—";
    const map = {
      qnn: ["NPU (QNN)", "badge-npu"], onnx: ["CPU (ONNX)", "badge-cpu"],
      motion: ["chưa có model", "badge-fallback"], heuristic: ["công thức vật lý", "badge-fallback"],
    };
    const [label, cls] = map[b] || [b, ""];
    el.className = "badge " + cls;
    el.textContent = `${prefix} · ${label}`;
    el.title = info && info.model_path ? info.model_path : "Chưa nạp model, đang dùng phương án dự phòng";
  }
  function setModels(m) {
    if (!m) return;
    state.models = m;
    backendBadge($("badgeDet"), "Detector", m.detector);
    backendBadge($("badgeConf"), "ConflictNet", m.conflict);
    const kv = [];
    for (const [name, i] of [["Detector", m.detector], ["ConflictNet", m.conflict]]) {
      kv.push([name, `${i.backend}${i.model_path ? " · " + i.model_path : " · không cần file model"}`]);
      if (i.input) kv.push(["  đầu vào", `${JSON.stringify(i.input.shape)} ${i.input.type}`]);
      if (i.providers) kv.push(["  provider", i.providers.join(", ")]);
      if (i.num_classes) kv.push(["  số lớp", i.num_classes]);
    }
    kv.push(["Nạp lúc", new Date(m.loaded_at * 1000).toLocaleString("vi-VN")]);
    $("modelInfo").innerHTML = kv.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  }
  const SRC_STATUS = { running: "đang chạy", connecting: "đang kết nối", reconnecting: "đang kết nối lại", error: "lỗi", ended: "đã hết video", idle: "chờ" };
  function setSource(s) {
    if (!s) return;
    state.source = s;
    const typ = { file: "File", rtsp: "RTSP", usb: "Camera USB" }[s.type] || s.type;
    $("srcLabel").textContent = `${typ} · ${s.uri} · ${SRC_STATUS[s.status] || s.status}`;
    $("sourceInfo").innerHTML = [
      ["Loại", typ], ["Địa chỉ", s.uri], ["Trạng thái", SRC_STATUS[s.status] || s.status],
      ["Độ phân giải", s.size ? s.size.join(" × ") : "—"], ["FPS nguồn", s.fps || "—"], ["Khung đã đọc", s.frames_read],
      ...(s.error ? [["Lỗi", s.error]] : []),
    ].map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  }

  // ------------------------------------------------------------ frame results
  function onResult(msg) {
    state.last = msg;
    $("kFps").textContent = msg.fps.toFixed(1);
    $("kLat").textContent = msg.latency_ms.total.toFixed(1);
    $("kTracks").textContent = msg.tracks.length;
    const counts = {};
    for (const t of msg.tracks) counts[t.cls] = (counts[t.cls] || 0) + 1;
    $("kClasses").textContent = Object.keys(counts).length ? Object.entries(counts).map(([c, n]) => `${n} ${vi(c)}`).join(" · ") : "không có";
    for (const a of msg.alerts) addAlert(a, true);
    updateTrails(msg);
    renderLatency(msg.latency_ms);
    if (state.paused) return;
    if (msg.jpeg) {
      img.onload = () => draw(msg);
      img.src = "data:image/jpeg;base64," + msg.jpeg;
    } else draw(msg);
    if (!$("tabMap").classList.contains("hidden")) drawBev(msg);
  }

  function updateTrails(msg) {
    const seen = new Set();
    for (const t of msg.tracks) {
      seen.add(t.id);
      const p = [(t.bbox[0] + t.bbox[2]) / 2, t.bbox[3]];
      const arr = state.trails.get(t.id) || [];
      arr.push(p);
      if (arr.length > 30) arr.shift();
      state.trails.set(t.id, arr);
    }
    for (const id of state.trails.keys()) if (!seen.has(id)) state.trails.delete(id);
  }

  function draw(msg) {
    $("stageEmpty").classList.add("hidden");
    const s = msg.preview_scale || 1;
    const w = msg.jpeg ? img.naturalWidth : Math.round(msg.image_size[0] * s);
    const h = msg.jpeg ? img.naturalHeight : Math.round(msg.image_size[1] * s);
    if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
    if (msg.jpeg) ctx.drawImage(img, 0, 0); else { ctx.fillStyle = "#111"; ctx.fillRect(0, 0, w, h); }
    const fs = Math.max(11, Math.round(w / 75));
    ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    ctx.lineJoin = "round";

    if ($("optTrails").checked) {
      for (const [id, pts] of state.trails) {
        if (pts.length < 2) continue;
        ctx.strokeStyle = colorFor(id); ctx.globalAlpha = 0.7; ctx.lineWidth = 2;
        ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s))); ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }
    const conflictIds = new Set(msg.conflicts.flatMap((c) => c.track_ids));
    for (const t of msg.tracks) {
      const [x1, y1, x2, y2] = t.bbox.map((v) => v * s);
      const c = conflictIds.has(t.id) ? "#ff2d55" : colorFor(t.id);
      if ($("optBoxes").checked) {
        ctx.strokeStyle = c; ctx.lineWidth = conflictIds.has(t.id) ? 3 : 2;
        roundRect(x1, y1, x2 - x1, y2 - y1, 4); ctx.stroke();
      }
      if ($("optLabels").checked) {
        const label = `#${t.id} ${vi(t.cls)} · ${kmh(t.speed_mps)} km/h`;
        const tw = ctx.measureText(label).width + 10, th = fs + 8;
        const ly = y1 - th - 2 < 0 ? y1 + 2 : y1 - th - 2;
        ctx.fillStyle = c; roundRect(x1, ly, tw, th, 4); ctx.fill();
        ctx.fillStyle = "#0b0f14"; ctx.fillText(label, x1 + 5, ly + th - 6);
      }
    }
    if ($("optConflicts").checked) {
      const byId = new Map(msg.tracks.map((t) => [t.id, t]));
      for (const cf of msg.conflicts) {
        const a = byId.get(cf.track_ids[0]), b = byId.get(cf.track_ids[1]);
        if (!a || !b) continue;
        const pa = [((a.bbox[0] + a.bbox[2]) / 2) * s, a.bbox[3] * s];
        const pb = [((b.bbox[0] + b.bbox[2]) / 2) * s, b.bbox[3] * s];
        ctx.strokeStyle = "#ff2d55"; ctx.lineWidth = 3; ctx.setLineDash([8, 6]);
        ctx.beginPath(); ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.stroke(); ctx.setLineDash([]);
        const label = `Va chạm sau ${cf.ttc_s}s · cách ${cf.min_distance_m}m`;
        const mx = (pa[0] + pb[0]) / 2, my = (pa[1] + pb[1]) / 2;
        const tw = ctx.measureText(label).width + 12, th = fs + 10;
        ctx.fillStyle = "rgba(255,45,85,.95)"; roundRect(mx - tw / 2, my - th / 2, tw, th, 6); ctx.fill();
        ctx.fillStyle = "#fff"; ctx.fillText(label, mx - tw / 2 + 6, my + fs / 2 - 1);
      }
    }
    $("hud").textContent = `#${msg.frame_id} · ${msg.image_size[0]}×${msg.image_size[1]} · ${msg.detections} phát hiện`;
  }
  function roundRect(x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  // ------------------------------------------------------------ bird's eye view
  function drawBev(msg) {
    const W = bev.width, H = bev.height, css = getComputedStyle(root);
    bctx.clearRect(0, 0, W, H);
    const tracks = msg.tracks;
    const xs = tracks.map((t) => t.ground[0]), ys = tracks.map((t) => t.ground[1]);
    const cx = xs.length ? (Math.min(...xs) + Math.max(...xs)) / 2 : 0, cy = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : 0;
    const span = Math.max(30, xs.length ? Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 1.4 : 0);
    const k = W / span;
    const P = (x, y) => [W / 2 + (x - cx) * k, H / 2 - (y - cy) * k];
    const step = span > 120 ? 20 : span > 60 ? 10 : 5;
    bctx.strokeStyle = css.getPropertyValue("--line"); bctx.lineWidth = 1;
    for (let gx = Math.floor((cx - span) / step) * step; gx <= cx + span; gx += step) { const [x] = P(gx, 0); bctx.beginPath(); bctx.moveTo(x, 0); bctx.lineTo(x, H); bctx.stroke(); }
    for (let gy = Math.floor((cy - span) / step) * step; gy <= cy + span; gy += step) { const [, y] = P(0, gy); bctx.beginPath(); bctx.moveTo(0, y); bctx.lineTo(W, y); bctx.stroke(); }
    $("bevScale").textContent = `Lưới ${step} m`;
    for (const cf of msg.conflicts) {
      const [mx, my] = P(...cf.meeting_point);
      bctx.fillStyle = "rgba(255,45,85,.22)"; bctx.beginPath(); bctx.arc(mx, my, Math.max(14, 2.5 * k), 0, Math.PI * 2); bctx.fill();
    }
    bctx.font = "600 12px Inter, system-ui";
    for (const t of tracks) {
      const [x, y] = P(t.ground[0], t.ground[1]);
      const c = colorFor(t.id);
      bctx.strokeStyle = c; bctx.lineWidth = 2;
      const [vx, vy] = [x + t.velocity[0] * k * 1.5, y - t.velocity[1] * k * 1.5];
      bctx.beginPath(); bctx.moveTo(x, y); bctx.lineTo(vx, vy); bctx.stroke();
      const ang = Math.atan2(vy - y, vx - x);
      if (t.speed_mps > 0.3) {
        bctx.beginPath(); bctx.moveTo(vx, vy);
        bctx.lineTo(vx - 8 * Math.cos(ang - 0.4), vy - 8 * Math.sin(ang - 0.4));
        bctx.lineTo(vx - 8 * Math.cos(ang + 0.4), vy - 8 * Math.sin(ang + 0.4)); bctx.closePath(); bctx.fillStyle = c; bctx.fill();
      }
      bctx.fillStyle = c; bctx.beginPath(); bctx.arc(x, y, 6, 0, Math.PI * 2); bctx.fill();
      bctx.fillStyle = css.getPropertyValue("--ink"); bctx.fillText(`#${t.id}`, x + 8, y - 8);
    }
    if (!tracks.length) { bctx.fillStyle = css.getPropertyValue("--muted"); bctx.fillText("Chưa có đối tượng", W / 2 - 50, H / 2); }
  }

  // ------------------------------------------------------------ latency
  const LAT = [["detector", "Detector"], ["homography", "Homography"], ["tracker", "Tracker"], ["conflict", "ConflictNet"], ["alerts", "Cảnh báo"]];
  function renderLatency(l) {
    const max = Math.max(1, l.total);
    $("latBars").innerHTML = LAT.map(([k, name]) =>
      `<div class="bar-row"><span>${name}</span><div class="bar"><i style="width:${Math.min(100, (l[k] / max) * 100)}%"></i></div><span class="bar-val">${l[k].toFixed(2)} ms</span></div>`
    ).join("") + `<div class="bar-row"><b>Tổng</b><span></span><b class="bar-val">${l.total.toFixed(1)} ms</b></div>`;
  }

  // ------------------------------------------------------------ alerts
  function addAlert(a, live) {
    if (state.alerts.some((x) => x.id === a.id)) return;
    state.alerts.unshift(a);
    if (state.alerts.length > 300) state.alerts.pop();
    renderAlerts(live ? a.id : null);
    if (live) { showBanner(a); beep(a.level === "critical"); }
  }
  function showBanner(a) {
    const b = $("banner"), crit = a.level === "critical";
    b.className = "banner" + (crit ? "" : " warning");
    b.innerHTML = `<svg viewBox="0 0 24 24"><path d="M12 3l9 16H3z"/><path d="M12 10v4M12 17v.5"/></svg>
      <span>${crit ? "NGUY HIỂM" : "Cảnh báo"}: ${esc(vi(a.objects[0].cls))} #${a.track_ids[0]} và ${esc(vi(a.objects[1].cls))} #${a.track_ids[1]} có thể va chạm sau ${a.ttc_s}s</span>`;
    clearTimeout(state.bannerTimer);
    state.bannerTimer = setTimeout(() => b.classList.add("hidden"), 3500);
  }
  function renderAlerts(freshId) {
    const list = state.filter ? state.alerts.filter((a) => a.level === state.filter) : state.alerts;
    const crit = state.alerts.filter((a) => a.level === "critical").length;
    $("kAlerts").textContent = state.alerts.length;
    $("kCritical").textContent = crit;
    const cnt = $("tabAlertCount");
    cnt.textContent = state.alerts.length; cnt.dataset.zero = state.alerts.length ? "0" : "1";
    $("alertEmpty").classList.toggle("hidden", list.length > 0);
    $("alertList").innerHTML = list.slice(0, 100).map((a) => `
      <li class="alert-item ${a.level}${a.id === freshId ? " fresh" : ""}" data-id="${a.id}">
        <div class="alert-top"><span class="alert-title">${esc(vi(a.objects[0].cls))} #${a.track_ids[0]} ↔ ${esc(vi(a.objects[1].cls))} #${a.track_ids[1]}</span>
          <span class="lvl ${a.level}">${a.level === "critical" ? "Nguy hiểm" : "Cảnh báo"}</span></div>
        <div class="alert-meta"><span>TTC <b>${a.ttc_s}s</b></span><span>Cách <b>${a.min_distance_m}m</b></span><span>Điểm <b>${a.score}</b></span></div>
        <div class="alert-time">${fmtTime(a.ts)} · khung ${a.frame_id}</div>
      </li>`).join("");
  }
  $("alertList").onclick = (e) => {
    const li = e.target.closest(".alert-item");
    if (!li) return;
    const a = state.alerts.find((x) => x.id === li.dataset.id);
    const d = $("alertDetail");
    if (!a || state.selected === a.id) { d.classList.add("hidden"); state.selected = null; return; }
    state.selected = a.id;
    d.classList.remove("hidden");
    d.innerHTML = `<div class="row between"><b>Chi tiết cảnh báo ${esc(a.id)}</b><button class="btn btn-ghost btn-sm" id="copyAlert">Sao chép JSON</button></div>
      <dl class="kv" style="margin-top:8px">
        <dt>Thời điểm</dt><dd>${esc(new Date(a.ts).toLocaleString("vi-VN"))}</dd>
        <dt>Điểm gặp</dt><dd>(${a.meeting_point.join(", ")}) m</dd>
        ${a.objects.map((o) => `<dt>#${o.id} ${esc(vi(o.cls))}</dt><dd>${kmh(o.speed_mps)} km/h · tại (${o.ground.join(", ")}) m</dd>`).join("")}
      </dl><pre>${esc(JSON.stringify(a, null, 2))}</pre>`;
    $("copyAlert").onclick = () => navigator.clipboard.writeText(JSON.stringify(a)).then(() => toast("Đã sao chép", "ok"));
  };
  $$("[data-level]").forEach((b) => b.onclick = () => {
    $$("[data-level]").forEach((x) => x.classList.toggle("active", x === b));
    state.filter = b.dataset.level; renderAlerts();
  });
  $("clearAlerts").onclick = () => { state.alerts = []; $("alertDetail").classList.add("hidden"); renderAlerts(); };

  // ------------------------------------------------------------ tabs
  $$(".tab").forEach((t) => t.onclick = () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $$(".tab-body").forEach((b) => b.classList.toggle("hidden", b.dataset.body !== t.dataset.tab));
    if (t.dataset.tab === "map" && state.last) drawBev(state.last);
    if (t.dataset.tab === "system") refreshServer();
  });

  // ------------------------------------------------------------ toolbar
  function setPaused(p) {
    state.paused = p;
    $("pauseBtn").textContent = p ? "Tiếp tục" : "Tạm dừng";
    $("pauseBtn").classList.toggle("on", p);
    $("stagePaused").classList.toggle("hidden", !p);
  }
  $("pauseBtn").onclick = () => setPaused(!state.paused);
  $("snapBtn").onclick = () => {
    const a = document.createElement("a");
    a.download = `tie-${new Date().toISOString().replace(/[:.]/g, "-")}.png`;
    a.href = view.toDataURL("image/png"); a.click();
  };
  $("fullBtn").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("stage").requestFullscreen();
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); setPaused(!state.paused); }
    if (e.key === "f" || e.key === "F") $("fullBtn").click();
    if (e.key === "s" || e.key === "S") $("soundBtn").click();
  });

  // ------------------------------------------------------------ settings
  const sliders = [["sThreshold", "oThreshold", 2], ["sTtc", "oTtc", 1], ["sDist", "oDist", 1], ["sConf", "oConf", 2]];
  sliders.forEach(([s, o, d]) => { $(s).oninput = () => ($(o).textContent = Number($(s).value).toFixed(d)); });
  function setSlider(id, v) { if (v == null) return; $(id).value = v; $(id).dispatchEvent(new Event("input")); }
  async function loadConfig() {
    try {
      const c = await api("GET", "/api/config");
      state.config = c;
      setSlider("sThreshold", c.conflict.threshold); setSlider("sTtc", c.conflict.ttc_threshold_s);
      setSlider("sDist", c.conflict.min_distance_m); setSlider("sConf", c.detector.conf_threshold);
      $("bevCalib").textContent = c.homography.image_points && c.homography.image_points.length >= 4 ? "Đã hiệu chỉnh homography" : `Chưa hiệu chỉnh (${c.homography.meters_per_pixel} m/px)`;
    } catch (e) { /* not ready */ }
  }
  $("applyThresholds").onclick = async (e) => {
    e.target.disabled = true;
    try {
      await api("PATCH", "/api/config", { section: "conflict", values: { threshold: +$("sThreshold").value, ttc_threshold_s: +$("sTtc").value, min_distance_m: +$("sDist").value } });
      await api("PATCH", "/api/config", { section: "detector", values: { conf_threshold: +$("sConf").value } });
      toast("Đã áp dụng ngưỡng mới", "ok");
    } catch (err) { toast("Không áp dụng được: " + err.message, "error"); }
    e.target.disabled = false;
  };
  const SRC_HELP = {
    file: ["Đường dẫn file trong container", "/data/videos/sample.mp4", "Video đặt trong thư mục data/videos sẽ thấy ở /data/videos"],
    rtsp: ["Địa chỉ RTSP", "rtsp://user:pass@192.168.1.10:554/stream1", "Camera IP hoặc rtsp://rtsp-sim:8554/cam1 khi chạy profile rtsp"],
    usb: ["Chỉ số hoặc thiết bị camera", "0", "0 cho /dev/video0. Cần map thiết bị vào container (xem README)"],
  };
  let srcType = "file";
  $$("[data-type]").forEach((b) => b.onclick = () => {
    srcType = b.dataset.type;
    $$("[data-type]").forEach((x) => x.classList.toggle("active", x === b));
    const [label, ph, hint] = SRC_HELP[srcType];
    $("srcUriLabel").textContent = label; $("srcUri").placeholder = ph; $("srcHint").textContent = hint;
  });
  $("applySource").onclick = async (e) => {
    const uri = $("srcUri").value.trim();
    if (!uri) { toast("Nhập địa chỉ nguồn trước", "error"); return; }
    e.target.disabled = true;
    try { setSource(await api("POST", "/api/source", { type: srcType, uri })); state.trails.clear(); toast("Đã đổi nguồn video", "ok"); }
    catch (err) { toast("Không đổi được nguồn: " + err.message, "error"); }
    e.target.disabled = false;
  };
  $("reloadModels").onclick = async (e) => {
    e.target.disabled = true;
    try { setModels(await api("POST", "/api/models/reload")); toast("Đã nạp lại model", "ok"); }
    catch (err) { toast(err.message, "error"); }
    e.target.disabled = false;
  };

  // ------------------------------------------------------------ polling
  async function refreshServer() {
    try {
      const h = await api("GET", "/api/health");
      setSource(h.source);
      const st = h.stats;
      $("serverInfo").innerHTML = [
        ["Trạng thái", h.status === "ok" ? "bình thường" : "có vấn đề"], ["Phiên bản", h.version], ["Thời gian chạy", fmtDur(st.uptime_s)],
        ["Khung đã xử lý", st.frames_processed.toLocaleString("vi-VN")], ["Tổng cảnh báo", st.alerts_total],
        ["ONNX Runtime", h.onnxruntime_providers.join(", ")], ...(st.last_error ? [["Lỗi gần nhất", st.last_error]] : []),
      ].map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
      if (st.last_error && !refreshServer.warned) { toast(st.last_error, "error"); refreshServer.warned = true; }
      if (!st.last_error) refreshServer.warned = false;
      if (!state.models || state.models.loaded_at !== undefined) {
        const m = await api("GET", "/api/models");
        if (!state.models || m.loaded_at !== state.models.loaded_at) setModels(m);
      }
    } catch (e) { /* offline */ }
  }
  const fmtDur = (s) => { s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return h ? `${h} giờ ${m} phút` : m ? `${m} phút ${s % 60} giây` : `${s} giây`; };

  async function init() {
    try {
      const [al] = await Promise.all([api("GET", "/api/alerts?limit=100"), loadConfig(), refreshServer()]);
      al.alerts.slice().reverse().forEach((a) => addAlert(a, false));
    } catch (e) { /* server not ready */ }
    renderAlerts();
    connect();
    setInterval(refreshServer, 5000);
  }
  init();
})();
