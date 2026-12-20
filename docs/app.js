/* ATLAS-1 chat interface: drives the field engine and draws the latent field. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const logEl = $("log"), inputEl = $("input"), sendEl = $("send");
  const canvas = $("field"), ctx = canvas.getContext("2d");

  let engine = null;
  let ready = false;
  let busy = false;
  let history = []; // [{role, text}]
  let particles = [];
  let lastReplyTokens = null;
  let stopRequested = false;
  let currentIds = [];      // token ids of the sequence currently in the field
  let screen = [];          // last drawn particle positions, for hover inspection

  // ------------------------------------------------------------- bootstrapping
  async function boot() {
    setNote("Downloading the particle field weights…");
    try {
      engine = await AtlasEngine.load("./model");
      ready = true;
      describeCheckpoint();
      $("ckptBadge").classList.add("live");
      setNote(engineNote());
      if (engine.meta.val_loss > 4.2) {
        setNote(
          "This checkpoint is early in training, so the field is still mostly babble. " +
          "The architecture, the trainer and this engine are complete; the weights improve with every training run."
        );
      }
    } catch (err) {
      console.error(err);
      $("ckptBadge").textContent = "no checkpoint";
      $("ckptBadge").classList.add("training");
      setNote(
        "No trained weights are published yet. The training workflow writes docs/model/ after each stage; " +
        "reload once it has produced a checkpoint."
      );
    }
  }

  function describeCheckpoint() {
    const m = engine.meta || {};
    const bits = [];
    if (m.stage) bits.push(m.stage);
    if (m.step) bits.push("step " + Number(m.step).toLocaleString());
    if (m.val_loss !== undefined) bits.push("val " + Number(m.val_loss).toFixed(2));
    $("ckptBadge").textContent = bits.length ? bits.join(" · ") : "untrained";
    if (m.training) $("ckptBadge").classList.add("training");
  }

  function engineNote() {
    const c = engine.cfg;
    const p = engine.meta.params ? (engine.meta.params / 1e6).toFixed(1) + "M" : "";
    return (
      `Field of ${c.d_field} dimensions, ${c.n_regions} regions of ` +
      `${c.region_dims.join("/")} dims, ${c.n_blocks} blocks × ${c.n_steps} relaxation steps` +
      (p ? `, ${p} parameters.` : ".")
    );
  }

  function setNote(t) { $("note").textContent = t; }

  // ----------------------------------------------------------------- helpers
  function addMessage(role, text, opts) {
    const art = document.createElement("article");
    art.className = "msg " + role;
    const body = document.createElement("div");
    body.className = "bubble";
    if (opts && opts.label) {
      const r = document.createElement("div");
      r.className = "role";
      r.textContent = opts.label;
      art.appendChild(r);
    }
    const p = document.createElement("p");
    p.textContent = text;
    body.appendChild(p);
    if (opts && opts.caret) {
      const c = document.createElement("span");
      c.className = "caret";
      body.appendChild(c);
    }
    art.appendChild(body);
    logEl.appendChild(art);
    logEl.scrollTop = logEl.scrollHeight;
    return { art, p, body };
  }

  function addCopyButton(node, getText) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "copy";
    b.textContent = "copy";
    b.addEventListener("click", async () => {
      const text = getText().trim();
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        b.textContent = "copied";
      } catch (e) {
        b.textContent = "copy failed";
      }
      setTimeout(() => { b.textContent = "copy"; }, 1400);
    });
    node.body.appendChild(b);
  }

  function metaLine(node, text) {
    const d = document.createElement("div");
    d.className = "meta";
    d.textContent = text;
    node.art.appendChild(d);
    return d;
  }

  const yieldFrame = () => new Promise((r) => setTimeout(r, 0));

  function setBusy(v) {
    busy = v;
    if (v) $("stop").textContent = "Stop";
    sendEl.disabled = v;
    $("stop").hidden = !v;
    inputEl.setAttribute("aria-busy", v ? "true" : "false");
    document.body.classList.toggle("generating", v);
  }

  const MODE_HINT = {
    "<quick>": "quick: one forward pass, answers immediately",
    "<light>": "light: a short pass, minimal internal reasoning",
    "<moderate>": "moderate: the field decides how much to deliberate",
    "<high>": "high: writes a reasoning trace before the answer",
    "<max>": "max: longest reasoning trace before the answer",
  };

  function syncModeHint() {
    $("modeHint").textContent = MODE_HINT[$("mode").value] || MODE_HINT["<moderate>"];
  }

  function buildPrompt(userText, think) {
    const tok = engine.tok;
    const turns = history.concat([{ role: "user", text: userText }]);
    let ids = [tok.bos];
    for (const t of turns) {
      ids.push(t.role === "user" ? tok.user : tok.assistant);
      ids = ids.concat(tok.encode(t.text));
      ids.push(tok.end);
    }
    ids.push(tok.assistant);
    ids.push(tok.specials[$("mode").value] ?? tok.modeIds?.moderate ?? 0);
    if (think) ids.push(tok.specials[" thinking"]);
    const limit = Math.min(engine.maxSeq - 8, 176);
    if (ids.length > limit) ids = [tok.bos].concat(ids.slice(ids.length - limit + 1));
    currentIds = ids.slice();
    return ids;
  }

  // -------------------------------------------------------------- generation
  async function respond(userText) {
    setBusy(true);
    stopRequested = false;
    const t0 = performance.now();
    const modeValue = $("mode").value;
    const deep = modeValue === "<high>" || modeValue === "<max>";
    const promptIds = buildPrompt(userText, deep);
    const node = addMessage("assistant", "", { label: "field", caret: true });
    node.p.textContent = "";
    const caret = node.body.querySelector(".caret");

    const maxNew = Math.min(parseInt($("len").value, 10), engine.maxSeq - promptIds.length - 1);
    const temperature = parseFloat($("temp").value);
    let state = (Date.now() ^ 0x9e3779b9) >>> 0;
    const rng = () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296;
    };

    let out;
    try {
      out = engine.run(promptIds, { causal: true, fresh: true });
    } catch (e) {
      node.p.textContent = "The conversation no longer fits in the field. Press “clear field” to start again.";
      caret.remove();
      setBusy(false);
      return;
    }

    const seq = promptIds.slice();
    const produced = [];
    let stopped = false;
    for (let i = 0; i < maxNew; i++) {
      if (stopRequested) { stopped = true; break; }
      if (!out.length) break;
      const id = engine._sample(out[0].logit, temperature, 40, rng);
      produced.push(id);
      seq.push(id);
      currentIds = seq;
      node.p.textContent = engine.tok.decode(produced);
      logEl.scrollTop = logEl.scrollHeight;
      if (i % 2 === 0) {
        particles = engine.snapshot();
        draw();
      }
      if (engine.tok.isSpecial(id) && id !== engine.tok.eos) {
        // the field emitted a control token; stop rather than print it
        if (id === engine.tok.end || id === engine.tok.eos) { stopped = true; break; }
      }
      await yieldFrame();
      if (engine.n >= engine.maxSeq) break;
      out = engine.run([id], { causal: true, fresh: false });
    }

    // ---- bidirectional self-correction ------------------------------------
    let revised = 0;
    let finalIds = produced;
    if ($("revise").checked && produced.length > 3 && !stopRequested) {
      const noteEl = metaLine(node, "re-reading the field to repair weak tokens…");
      await yieldFrame();
      const before = produced.slice();
      const fixed = engine.refine(seq, promptIds.length, 1, 0.35);
      const reply = fixed.slice(promptIds.length);
      for (let i = 0; i < Math.min(before.length, reply.length); i++) if (before[i] !== reply[i]) revised++;
      node.p.textContent = engine.tok.decode(reply);
      lastReplyTokens = reply;
      finalIds = reply;
      if (revised > 0) noteEl.textContent = `self-correction repaired ${revised} token${revised > 1 ? "s" : ""}`;
      else noteEl.remove();
    }

    // ---- split reasoning trace from the answer ----------------------------
    const tokRef = engine.tok;
    const closeId = tokRef.specials["</think>"];
    const openId = tokRef.specials[" thinking"];
    const closeAt = finalIds.indexOf(closeId);
    if (closeAt > 0) {
      const thoughtIds = finalIds.slice(0, closeAt).filter((id) => id !== openId);
      const answerIds = finalIds.slice(closeAt + 1);
      const box = document.createElement("div");
      box.className = "thought";
      const lab = document.createElement("div");
      lab.className = "thought-lab";
      lab.textContent = "reasoning";
      const tp = document.createElement("p");
      tp.textContent = tokRef.decode(thoughtIds).trim() || "(the field thought nothing)";
      box.appendChild(lab);
      box.appendChild(tp);
      node.body.insertBefore(box, node.p);
      node.p.textContent = tokRef.decode(answerIds);
    }

    caret.remove();
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const nTok = produced.length;
    metaLine(node, `${nTok} tokens · ${(nTok / Math.max(dt, 0.001)).toFixed(1)} tok/s · ${dt}s on this device` +
      (stopped ? " · stopped" : ""));

    history.push({ role: "user", text: userText });
    history.push({ role: "assistant", text: node.p.textContent });
    particles = engine.snapshot();
    draw();
    addCopyButton(node, () => node.p.textContent);
    setBusy(false);
    stopRequested = false;
    inputEl.focus();
    void lastReplyTokens;
  }

  // ------------------------------------------------------------- visualisation
  const DPR = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    const w = canvas.clientWidth || 320;
    canvas.width = Math.round(w * DPR);
    canvas.height = Math.round(w * DPR);
    draw();
  }

  function draw() {
    const W = canvas.width, H = canvas.height;
    if (!W || !H) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const cx = W / 2, cy = H / 2;

    ctx.strokeStyle = "rgba(125,211,252,0.06)";
    ctx.lineWidth = 1;
    for (let r = 0.18; r < 0.5; r += 0.16) {
      ctx.beginPath();
      ctx.arc(cx, cy, r * W, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (!particles.length) {
      $("fieldHint").style.display = "grid";
      return;
    }
    $("fieldHint").style.display = "none";

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of particles) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const spanX = Math.max(maxX - minX, 1e-3), spanY = Math.max(maxY - minY, 1e-3);
    const pad = 0.14 * W;
    const scale = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanY);
    const sx = (x) => pad + (x - minX) * scale + (W - 2 * pad - spanX * scale) / 2;
    const sy = (y) => H - (pad + (y - minY) * scale + (H - 2 * pad - spanY * scale) / 2);

    const total = particles.length;
    screen = [];
    particles.forEach((p, i) => {
      const x = sx(p.x), y = sy(p.y);
      const size = Math.max(0.12, Math.min(1, p.size));
      const r = (1.6 + 6.5 * size) * DPR;
      const hue = 196 + 120 * ((p.shape + 1) / 2);
      const fade = 0.28 + 0.55 * (total > 1 ? i / (total - 1) : 1);
      ctx.beginPath();
      ctx.fillStyle = `hsla(${hue}, 78%, ${52 + 18 * size}%, ${fade * (0.35 + 0.65 * size)})`;
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();

      if (i === total - 1) {
        ctx.beginPath();
        ctx.strokeStyle = "rgba(125,211,252,0.9)";
        ctx.lineWidth = 1.4 * DPR;
        ctx.arc(x, y, r + 4 * DPR, 0, Math.PI * 2);
        ctx.stroke();
      }

      screen.push({ x, y, r, pos: p.pos, size, shape: p.shape, gate: p.gate });

      const dl = Math.hypot(p.ux, p.uy);
      if (dl > 1e-6) {
        const len = (7 + 12 * size) * DPR;
        ctx.beginPath();
        ctx.strokeStyle = `hsla(${hue}, 70%, 70%, ${0.18 + 0.3 * size})`;
        ctx.lineWidth = 1 * DPR;
        ctx.moveTo(x, y);
        ctx.lineTo(x + (p.ux / dl) * len, y - (p.uy / dl) * len);
        ctx.stroke();
      }
    });

    // stats
    let meanSize = 0, meanGate = 0;
    for (const p of particles) { meanSize += p.size; meanGate += p.gate; }
    meanSize /= total; meanGate /= total;
    $("fieldCount").textContent = total + (total === 1 ? " particle" : " particles");
    $("stParticles").textContent = String(total);
    $("stSize").textContent = meanSize.toFixed(3);
    $("stGate").textContent = (meanGate * 100).toFixed(0) + "%";
    $("stCtx").textContent = engine ? engine.n + "/" + engine.maxSeq : "–";
  }

  // ------------------------------------------------------- particle inspector
  function inspect(ev) {
    const box = $("inspector");
    if (!screen.length || !currentIds.length) { box.hidden = true; return; }
    const rect = canvas.getBoundingClientRect();
    const mx = (ev.clientX - rect.left) * DPR;
    const my = (ev.clientY - rect.top) * DPR;
    let best = null, bestD = Infinity;
    for (const s of screen) {
      const d = Math.hypot(s.x - mx, s.y - my);
      if (d < s.r + 8 * DPR && d < bestD) { bestD = d; best = s; }
    }
    if (!best) { box.hidden = true; canvas.style.cursor = "default"; return; }
    const id = currentIds[best.pos];
    canvas.style.cursor = "crosshair";
    let text = id === undefined ? "?" : engine.tok.decode([id]);
    if (id !== undefined && engine.tok.isSpecial(id)) {
      const name = Object.keys(engine.tok.specials).find((k) => engine.tok.specials[k] === id);
      text = name ? "⟨" + name.replace(/[<>]/g, "") + "⟩" : text;
    }
    if (!text || !text.trim()) text = "␣";
    $("inspToken").textContent = text.trim().length > 18 ? text.trim().slice(0, 18) + "…" : text.trim();
    $("inspMetrics").textContent =
      `pos ${best.pos} · size ${best.size.toFixed(2)} · shape ${best.shape.toFixed(2)} · gate ${(best.gate * 100).toFixed(0)}%`;
    box.hidden = false;
  }

  function clearInspect() {
    $("inspector").hidden = true;
    canvas.style.cursor = "default";
  }

  // ---------------------------------------------------------------- controls
  function autosize() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
  }

  async function submit() {
    const text = inputEl.value.trim();
    if (!text || busy) return;
    if (!ready) { addMessage("assistant", "The field is still loading, one moment."); return; }
    inputEl.value = "";
    autosize();
    addMessage("user", text, { label: "you" });
    await respond(text);
  }

  $("composer").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  inputEl.addEventListener("input", autosize);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
  });
  document.querySelectorAll("#suggest button").forEach((b) => {
    b.addEventListener("click", () => { inputEl.value = b.dataset.q; submit(); });
  });
  canvas.addEventListener("mousemove", inspect);
  canvas.addEventListener("mouseleave", clearInspect);
  $("stop").addEventListener("click", () => { stopRequested = true; $("stop").textContent = "stopping…"; });
  $("mode").addEventListener("change", syncModeHint);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && busy) { stopRequested = true; }
  });
  $("temp").addEventListener("input", (e) => { $("tempv").textContent = Number(e.target.value).toFixed(2); });
  $("len").addEventListener("input", (e) => { $("lenv").textContent = e.target.value; });
  $("reset").addEventListener("click", () => {
    if (busy) return;
    history = [];
    particles = [];
    logEl.innerHTML = "";
    if (engine) engine.reset();
    addMessage("system", "Field cleared. Every conversation starts again from the pretrained field.");
    $("fieldCount").textContent = "0 particles";
    $("stParticles").textContent = "0";
    $("stSize").textContent = "–";
    $("stGate").textContent = "–";
    $("stCtx").textContent = engine ? "0/" + engine.maxSeq : "–";
    draw();
  });

  window.addEventListener("resize", resize);
  syncModeHint();
  resize();
  boot();
})();
