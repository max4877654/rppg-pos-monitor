(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const overlay = $("overlay");
  const octx = overlay.getContext("2d");
  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d", { willReadFrequently: false });

  let stream = null;
  let timer = null;
  let worker = null;
  let lastCaptureTs = 0;
  let inFlight = false;
  let framesSent = 0;
  let consecutiveErrors = 0;
  let lastOverlaySize = [640, 480];
  let lastState = null;
  let lastFpsStamp = performance.now();
  let lastFpsCount = 0;
  let measuredFps = 0;
  let bleDevice = null;
  let bleChar = null;
  let bleHr = null;
  let bleLastMs = 0;

  // Standard BLE Heart Rate Measurement (0x2A37): flags byte bit0 selects uint8 vs uint16 LE HR.
  function parseBleHeartRate(dv) {
    if (!dv || dv.byteLength < 2) return null;
    const flags = dv.getUint8(0);
    if (flags & 0x01) return dv.byteLength >= 3 ? dv.getUint16(1, true) : null;
    return dv.getUint8(1);
  }
  window.__rppgParseBle = parseBleHeartRate;

  function isBleFresh() {
    return bleHr !== null && (Date.now() - bleLastMs) < 8000;
  }

  function renderBleStatus() {
    const el = $("bleStatus");
    if (bleDevice && bleDevice.gatt && bleDevice.gatt.connected && isBleFresh()) {
      const ago = ((Date.now() - bleLastMs) / 1000).toFixed(1);
      el.textContent = `BLE strap: ${bleHr} bpm (${ago} s ago)`;
      el.style.color = "#15803d";
    } else if (bleDevice && bleDevice.gatt && bleDevice.gatt.connected) {
      el.textContent = "BLE connected, waiting for HR packets (wear strap?)";
      el.style.color = "#b45309";
    } else {
      el.textContent = "Optional live Bluetooth reference";
      el.style.color = "";
    }
    $("btnBle").textContent = (bleDevice && bleDevice.gatt && bleDevice.gatt.connected) ? "Disconnect strap" : "Connect HR Strap (BLE)";
  }

  function onBleNotify(ev) {
    const hr = parseBleHeartRate(ev.target.value);
    if (hr && hr >= 20 && hr <= 250) {
      bleHr = hr;
      bleLastMs = Date.now();
      renderBleStatus();
      updateReference(lastState ? lastState.hr_bpm : null);
    }
  }

  function onBleDisconnected() {
    bleChar = null;
    bleHr = null;
    renderBleStatus();
    updateReference(lastState ? lastState.hr_bpm : null);
  }

  async function connectBleStrap() {
    const statusEl = $("bleStatus");
    if (bleDevice && bleDevice.gatt && bleDevice.gatt.connected) {
      bleDevice.gatt.disconnect();
      return;
    }
    if (!navigator.bluetooth) {
      statusEl.textContent = "Web Bluetooth unavailable here — open http://127.0.0.1 in Microsoft Edge.";
      return;
    }
    try {
      bleDevice = await navigator.bluetooth.requestDevice({ filters: [{ services: ["heart_rate"] }] });
      statusEl.textContent = "Pairing with strap...";
      bleDevice.addEventListener("gattserverdisconnected", onBleDisconnected);
      const server = await bleDevice.gatt.connect();
      const svc = await server.getPrimaryService("heart_rate");
      bleChar = await svc.getCharacteristic("heart_rate_measurement");
      await bleChar.startNotifications();
      bleChar.addEventListener("characteristicvaluechanged", onBleNotify);
      statusEl.textContent = `Paired ${bleDevice.name || "strap"} — waiting for HR...`;
      renderBleStatus();
    } catch (err) {
      bleDevice = null;
      bleHr = null;
      renderBleStatus();
      // Graceful user-facing hint (never log to console.error)
      if (err && err.name === "NotFoundError") {
        statusEl.textContent = "Strap not selected/found: wear strap to wake it, and disconnect it from iGPSPORT App/head unit first.";
      } else {
        statusEl.textContent = "BLE connect cancelled/failed: " + (err && err.message ? err.message : String(err));
      }
    }
  }

  // Read-only diagnostics surface for automated smoke tests.
  window.__rppgDebug = { framesSent: 0, lastState: null, errors: 0, running: false };

  function showError(msg) {
    const el = $("errorBanner");
    el.textContent = msg;
    el.hidden = false;
  }
  function clearError() {
    $("errorBanner").hidden = true;
  }

  async function startCamera() {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("This browser does not expose getUserMedia. Open the page via http://127.0.0.1 (localhost is a secure context).");
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } },
        audio: false,
      });
    } catch (err) {
      showError("Camera access failed: " + (err && err.message ? err.message : String(err)) + " — check Windows camera privacy settings and close other apps using the camera.");
      return;
    }
    video.srcObject = stream;
    await video.play();
    await fetch("/api/reset", { method: "POST" });

    $("stage").classList.add("active");
    $("streamPill").textContent = "Camera live";
    $("streamPill").className = "stream-pill live";
    $("btnStart").disabled = true;
    $("btnStop").disabled = false;
    $("fpsPill").textContent = "sending...";
    window.__rppgDebug.running = true;
    lastFpsStamp = performance.now();
    lastFpsCount = 0;
    // Use a Web Worker timer: window.setInterval is clamped to 1000 ms in hidden/background tabs
    // (e.g. remote-desktop / occluded window), whereas dedicated worker timers keep 66 ms cadence.
    try {
      const blob = new Blob(["setInterval(() => postMessage(0), 66);"], { type: "application/javascript" });
      worker = new Worker(URL.createObjectURL(blob));
      worker.onmessage = () => sendFrame();
    } catch (e) {
      timer = setInterval(sendFrame, 66);
    }
  }

  function stopCamera() {
    if (worker) { worker.terminate(); worker = null; }
    if (timer) { clearInterval(timer); timer = null; }
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    video.srcObject = null;
    $("stage").classList.remove("active");
    $("streamPill").textContent = "Camera idle";
    $("streamPill").className = "stream-pill idle";
    $("fpsPill").textContent = "-- fps";
    $("btnStart").disabled = false;
    $("btnStop").disabled = true;
    window.__rppgDebug.running = false;
    clearOverlay();
    fetch("/api/reset", { method: "POST" }).catch(() => {});
    setIdleVitals();
  }

  async function resetSignal() {
    await fetch("/api/reset", { method: "POST" }).catch(() => {});
    lastState = null;
    window.__rppgDebug.lastState = null;
    setIdleVitals("Signal buffer cleared. Hold still while the monitor collects ~10 s of continuous data.");
  }

  function setIdleVitals(msg) {
    updateVitals({
      hr_bpm: null, quality: "warming",
      message: msg || "Camera stopped. Press Start Camera to begin.",
      buffer_s: 0, fs: 0, skin_ratio: 0, peak_concentration: 0, snr_db: 0, motion: 0,
      waveform: [], freqs_bpm: [], power_norm: [], peak_hr: null, face_found: false,
    });
  }

  async function sendFrame() {
    if (!stream || inFlight || video.readyState < 2) return;
    const now = performance.now();
    if (now - lastCaptureTs < 60) return; // cap ~16 Hz
    lastCaptureTs = now;
    inFlight = true;
    try {
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      if (offCanvas.width !== w || offCanvas.height !== h) { offCanvas.width = w; offCanvas.height = h; }
      offCtx.drawImage(video, 0, 0, w, h);
      // Synchronous toDataURL avoids Chromium's hidden-tab async timer throttling of canvas.toBlob
      // (measured toBlob latency jumping from 3 ms to >1000 ms after ~8 s in occluded windows).
      const dataUrl = offCanvas.toDataURL("image/jpeg", 0.85);
      const bin = atob(dataUrl.slice(dataUrl.indexOf(",") + 1));
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);

      const resp = await fetch("/api/frame", {
        method: "POST",
        headers: { "Content-Type": "image/jpeg", "X-Capture-Time-Ms": String(now) },
        body: bytes,
      });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      consecutiveErrors = 0;
      clearError();
      framesSent += 1;
      lastState = data;
      window.__rppgDebug.framesSent = framesSent;
      window.__rppgDebug.lastState = data;
      window.__rppgDebug.lastServerMs = data.server_ms;
      lastFpsCount += 1;
      const tEnd = performance.now();
      if (tEnd - lastFpsStamp >= 1000) {
        measuredFps = (lastFpsCount * 1000) / (tEnd - lastFpsStamp);
        $("fpsPill").textContent = measuredFps.toFixed(1) + " fps";
        lastFpsStamp = tEnd;
        lastFpsCount = 0;
      }
      drawOverlay(data);
      updateVitals(data);
    } catch (err) {
      consecutiveErrors += 1;
      window.__rppgDebug.errors += 1;
      if (consecutiveErrors >= 3) {
        showError("Lost connection to local processing server (" + (err.message || err) + "). Is app/server.py still running?");
      }
    } finally {
      inFlight = false;
    }
  }

  function clearOverlay() {
    octx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function drawOverlay(data) {
    if (data.frame_size && (overlay.width !== data.frame_size[0] || overlay.height !== data.frame_size[1])) {
      overlay.width = data.frame_size[0];
      overlay.height = data.frame_size[1];
    }
    clearOverlay();
    if (!$("showRois").checked || !data.face_found) return;

    // Both <video> and <canvas> use CSS transform: scaleX(-1), so unmirrored coordinates align directly.
    if (data.face_box) {
      const b = data.face_box;
      octx.lineWidth = Math.max(2, overlay.width * 0.004);
      octx.strokeStyle = "#22c55e";
      octx.strokeRect(b.x, b.y, b.w, b.h);
      // Counter-flip text inside a mirrored canvas so the label reads left-to-right on screen
      octx.save();
      octx.translate(b.x + b.w - 8, Math.max(18, b.y - 6));
      octx.scale(-1, 1);
      octx.fillStyle = "rgba(34,197,94,0.95)";
      octx.font = "600 " + Math.round(overlay.width * 0.022) + "px Segoe UI, sans-serif";
      octx.fillText("FACE", 0, 0);
      octx.restore();
    }
    if (data.rois) {
      for (const r of data.rois) {
        octx.fillStyle = "rgba(34, 211, 238, 0.24)";
        octx.fillRect(r.x, r.y, r.w, r.h);
        octx.lineWidth = 2;
        octx.strokeStyle = "#06b6d4";
        octx.strokeRect(r.x, r.y, r.w, r.h);
      }
    }
  }

  function updateVitals(d) {
    const q = d.quality || "warming";
    const badge = $("qualityBadge");
    badge.className = "badge " + q;
    badge.textContent = d.mode === "holding" ? "HOLDING" : (q === "good" ? "GOOD" : q === "fair" ? "FAIR" : q === "poor" ? "LOW · WITHHELD" : "WARMING UP");

    const hr = d.hr_bpm;
    $("hrValue").textContent = hr === null || hr === undefined ? "--" : Number(hr).toFixed(0);
    $("hrMessage").textContent = d.message || "";
    const srcText = d.signal_source === "green" ? "Green channel" : d.signal_source === "pos" ? "POS" : "--";
    $("methodTag").textContent = `Signal source: ${srcText} · Mode: ${d.mode || "idle"} · Face green level: ${d.mean_green || "--"}`;

    $("mBuffer").textContent = (d.buffer_s || 0).toFixed(1) + " s";
    $("mFs").textContent = d.fs ? d.fs.toFixed(1) + " Hz" : "-- Hz";
    $("mSkin").textContent = (d.skin_ratio !== undefined ? (d.skin_ratio * 100).toFixed(0) : "--") + " %";
    $("mConc").textContent = d.peak_concentration ? d.peak_concentration.toFixed(2) : "--";
    $("mSnr").textContent = d.snr_db ? d.snr_db.toFixed(1) + " dB" : "-- dB";
    $("mMotion").textContent = d.motion !== undefined ? Number(d.motion).toFixed(1) : "--";

    updateReference(hr);
    drawWave(d.waveform || []);
    drawSpectrum(d.freqs_bpm || [], d.power_norm || [], d.peak_hr);
  }

  function updateReference(hr) {
    const box = $("refCompare");
    if (isBleFresh()) {
      box.hidden = false;
      const ago = ((Date.now() - bleLastMs) / 1000).toFixed(1);
      if (hr === null || hr === undefined) {
        box.textContent = "BLE strap reference: " + bleHr + " bpm (rPPG currently withheld)";
      } else {
        const diff = hr - bleHr;
        box.textContent = "BLE strap: " + bleHr + " bpm · rPPG diff: " + (diff >= 0 ? "+" : "") + diff.toFixed(0) + " bpm (ref updated " + ago + " s ago)";
      }
      return;
    }
    const raw = $("refPr").value.trim();
    if (!raw || hr === null || hr === undefined) { box.hidden = true; return; }
    const ref = Number(raw);
    if (!isFinite(ref) || ref < 30 || ref > 220) { box.hidden = true; return; }
    const diff = hr - ref;
    box.hidden = false;
    box.textContent = "Oximeter entry: " + ref + " bpm · Difference: " + (diff >= 0 ? "+" : "") + diff.toFixed(1) + " bpm (manual, not synchronised)";
  }

  function setupHiDPI(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width * dpr));
    const h = Math.max(100, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawWave(wave) {
    const { ctx, w, h } = setupHiDPI($("waveCanvas"));
    const padL = 14, padR = 14, padT = 16, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, h / 2); ctx.lineTo(w - padR, h / 2);
    ctx.stroke();

    if (wave.length < 4) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${Math.round(h * 0.085)}px Segoe UI, sans-serif`;
      ctx.fillText("Waveform appears after the initial warm-up period", padL + 8, h / 2 - 12);
      return;
    }
    ctx.strokeStyle = "#0b6efd";
    ctx.lineWidth = Math.max(1.8, w * 0.0025);
    ctx.beginPath();
    for (let i = 0; i < wave.length; i++) {
      const x = padL + (i / (wave.length - 1)) * pw;
      const clamped = Math.max(-3.5, Math.min(3.5, wave[i]));
      const y = padT + (1 - (clamped + 3.5) / 7) * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = "#64748b";
    ctx.font = `${Math.round(h * 0.07)}px Segoe UI, sans-serif`;
    ctx.fillText("older", padL, h - 7);
    ctx.textAlign = "right";
    ctx.fillText("now", w - padR, h - 7);
    ctx.textAlign = "left";
  }

  function drawSpectrum(freqs, power, peakHr) {
    const { ctx, w, h } = setupHiDPI($("specCanvas"));
    const padL = 26, padR = 14, padT = 16, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const fMin = 45, fMax = 185;
    const xOf = (bpm) => padL + ((bpm - fMin) / (fMax - fMin)) * pw;

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (const bpm of [60, 90, 120, 150, 180]) {
      const x = xOf(bpm);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.font = `${Math.round(h * 0.07)}px Segoe UI, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(String(bpm), x, h - 8);
    }
    ctx.textAlign = "left";

    if (freqs.length && power.length) {
      const n = Math.min(freqs.length, power.length);
      const bw = Math.max(2, (pw / (fMax - fMin)) * 3.0);
      for (let i = 0; i < n; i++) {
        const f = freqs[i];
        if (f < fMin || f > fMax) continue;
        const bh = Math.max(1, power[i] * ph);
        ctx.fillStyle = "rgba(11, 110, 253, 0.55)";
        ctx.fillRect(xOf(f) - bw / 2, padT + ph - bh, bw, bh);
      }
    } else {
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${Math.round(h * 0.085)}px Segoe UI, sans-serif`;
      ctx.fillText("Spectrum unavailable until enough clean signal is buffered", padL + 8, h / 2 - 12);
    }
    if (peakHr) {
      const x = xOf(peakHr);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x, padT - 4); ctx.lineTo(x, h - padB); ctx.stroke();
      ctx.restore();
    }
  }

  $("btnStart").addEventListener("click", startCamera);
  $("btnStop").addEventListener("click", stopCamera);
  $("btnBle").addEventListener("click", connectBleStrap);
  $("btnReset").addEventListener("click", resetSignal);
  $("showRois").addEventListener("change", () => { if (lastState) drawOverlay(lastState); });
  $("refPr").addEventListener("input", () => { if (lastState) updateReference(lastState.hr_bpm); });
  window.addEventListener("beforeunload", () => { if (stream) stream.getTracks().forEach((t) => t.stop()); });
})();
