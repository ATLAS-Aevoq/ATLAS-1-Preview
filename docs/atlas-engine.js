/*
 * ATLAS-1 browser engine: a faithful float32 re-implementation of the PyTorch
 * particle-field forward pass.
 *
 * Nothing here is a simplification of the model. Particle state, energy-based
 * windowed interaction, the mass-weighted mean field, relaxation steps, region
 * subspaces and the readout are the same operations in the same order as
 * `atlas/model.py`. `tests/parity.py` checks the logits against PyTorch.
 *
 * Compute graph
 * -------------
 * Each of the `n_blocks` blocks contributes 1 region-mixing layer, `n_steps`
 * relaxation layers and 1 feed-forward layer, so the field is a chain of
 * layers. Every layer keeps the particle state of every position it has seen,
 * which means appending a token only computes that one token's row: under a
 * causal mask the particles behind it are already final.
 */
(function (global) {
  "use strict";

  const GELU_C = 0.7978845608028654;
  const LN_EPS = 1e-5;

  // ------------------------------------------------------------------ utils
  function lnorm(x, off, n, w, b, out, ooff) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[off + i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) {
      const t = x[off + i] - mean;
      v += t * t;
    }
    v /= n;
    const inv = 1 / Math.sqrt(v + LN_EPS);
    for (let i = 0; i < n; i++) out[ooff + i] = (x[off + i] - mean) * inv * w[i] + b[i];
  }

  function geluInPlace(a, off, n) {
    for (let i = 0; i < n; i++) {
      const x = a[off + i];
      a[off + i] = 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
    }
  }

  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  function softmaxInPlace(a, n) {
    let m = -Infinity;
    for (let i = 0; i < n; i++) if (a[i] > m) m = a[i];
    let s = 0;
    for (let i = 0; i < n; i++) {
      a[i] = Math.exp(a[i] - m);
      s += a[i];
    }
    const inv = 1 / s;
    for (let i = 0; i < n; i++) a[i] *= inv;
  }

  /**
   * out = x @ W where W is stored transposed ([outDim, inDim], row major), so
   * every output is a contiguous dot product. This is measurably faster in a
   * JS engine than the read-modify-write form and numerically equivalent.
   */
  function matvec(x, xoff, W, woff, inDim, outDim, out, ooff) {
    for (let j = 0; j < outDim; j++) {
      const base = woff + j * inDim;
      let acc = 0;
      for (let i = 0; i < inDim; i++) acc += x[xoff + i] * W[base + i];
      out[ooff + j] = acc;
    }
  }

  const half2float = (function () {
    return function (h) {
      const s = (h & 0x8000) >> 15;
      const e = (h & 0x7c00) >> 10;
      const f = h & 0x03ff;
      if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
      if (e === 0x1f) return f ? NaN : s ? -Infinity : Infinity;
      return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    };
  })();

  function toFloat32(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) out[i] = half2float(u16[i]);
    return out;
  }

  // -------------------------------------------------------------- tokenizer
  const PATTERN =
    "'s|'t|'re|'ve|'m|'ll|'d| ?[\\p{L}]+| ?[\\p{Nd}]+| ?[^\\s\\w]+|\\s+(?!\\S)|\\s+";
  const SPLIT = new RegExp(PATTERN, "gu");
  const ENCODER = new TextEncoder();
  const DECODER = new TextDecoder("utf-8");

  class Tokenizer {
    constructor(spec) {
      this.nSpecial = spec.n_special;
      this.specials = spec.specials;
      this.inv = {};
      for (const [k, v] of Object.entries(spec.specials)) this.inv[v] = k;
      this.ranks = new Map();
      this.merges = spec.merges;
      for (let r = 0; r < this.merges.length; r++) {
        const m = this.merges[r];
        this.ranks.set(m[0] * 1e6 + m[1], [r, m[2]]);
      }
      this.vocabSize = spec.vocab_size;
      this.bytes = new Array(this.vocabSize);
      for (let b = 0; b < 256; b++) this.bytes[this.nSpecial + b] = Uint8Array.of(b);
      for (const m of this.merges) {
        const ba = this.bytes[m[0]], bb = this.bytes[m[1]];
        const out = new Uint8Array(ba.length + bb.length);
        out.set(ba, 0);
        out.set(bb, ba.length);
        this.bytes[m[2]] = out;
      }
      this.cache = new Map();
    }

    get bos() { return this.specials["<bos>"]; }
    get eos() { return this.specials["<eos>"]; }
    get user() { return this.specials["<user>"]; }
    get assistant() { return this.specials["<assistant>"]; }
    get end() { return this.specials["<end>"]; }

    _piece(bytes) {
      const w = new Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) w[i] = this.nSpecial + bytes[i];
      while (w.length > 1) {
        let bestRank = Infinity, bestI = -1, bestId = -1;
        for (let i = 0; i < w.length - 1; i++) {
          const r = this.ranks.get(w[i] * 1e6 + w[i + 1]);
          if (r && r[0] < bestRank) {
            bestRank = r[0];
            bestI = i;
            bestId = r[1];
          }
        }
        if (bestI < 0) break;
        w.splice(bestI, 2, bestId);
      }
      return w;
    }

    encode(text) {
      const out = [];
      const pieces = text.match(SPLIT) || [];
      for (const p of pieces) {
        let ids = this.cache.get(p);
        if (!ids) {
          ids = this._piece(ENCODER.encode(p));
          this.cache.set(p, ids);
        }
        for (const id of ids) out.push(id);
      }
      return out;
    }

    decode(ids) {
      let total = 0;
      const parts = [];
      for (const id of ids) {
        if (id < this.nSpecial) continue;
        const b = this.bytes[id];
        if (!b) continue;
        parts.push(b);
        total += b.length;
      }
      const buf = new Uint8Array(total);
      let off = 0;
      for (const b of parts) {
        buf.set(b, off);
        off += b.length;
      }
      return DECODER.decode(buf);
    }

    isSpecial(id) { return id < this.nSpecial; }
    name(id) { return this.inv[id] || null; }
  }

  // ----------------------------------------------------------------- engine
  class AtlasEngine {
    constructor(model, weightsBuf, tokSpec) {
      this.cfg = model.config;
      this.meta = model.meta || {};
      this.proj = model.proj || null;
      this.tok = new Tokenizer(tokSpec);
      this.t = {};
      if (model.dtype === "float32") {
        const raw32 = new Float32Array(weightsBuf);
        for (const [name, info] of Object.entries(model.tensors)) {
          const start = info.offset / 4;
          this.t[name] = raw32.slice(start, start + info.n);
        }
      } else {
        const raw = new Uint16Array(weightsBuf);
        for (const [name, info] of Object.entries(model.tensors)) {
          const start = info.offset / 2;
          this.t[name] = toFloat32(raw.subarray(start, start + info.n));
        }
      }
      this.shape = {};
      for (const [name, info] of Object.entries(model.tensors)) this.shape[name] = info.shape;
      const toTranspose = ["w_u", "w_a", "w_g", "w_qkv", "w_delta", "w1", "w2", "w_region"];
      for (let b = 0; b < model.config.n_blocks; b++) {
        toTranspose.push(`b${b}.w_qkv`, `b${b}.w_delta`, `b${b}.w1`, `b${b}.w2`, `b${b}.w_region`);
        for (let r = 0; r < model.config.region_dims.length; r++) {
          toTranspose.push(`b${b}.region_in.${r}`, `b${b}.region_out.${r}`);
        }
      }
      for (const name of toTranspose) {
        const src = this.t[name];
        if (!src) continue;
        const sh = this.shape[name];
        const inD = sh[0], outD = sh[1];
        const dst = new Float32Array(inD * outD);
        for (let j = 0; j < outD; j++) {
          for (let i = 0; i < inD; i++) dst[j * inD + i] = src[i * outD + j];
        }
        this.t[name] = dst;
      }
      const c = this.cfg;
      this.d = c.d_field;
      this.S = c.d_shape;
      this.H = c.n_heads;
      this.hd = this.d / this.H;
      this.W = c.window;
      this.R = c.region_dims.length;
      this.dff = c.d_ff;
      this.blocks = c.n_blocks;
      this.steps = c.n_steps;
      this.maxSeq = c.max_seq;
      this.V = c.vocab_size;
      this.nLayers = this.blocks * (2 + this.steps);
      this._alloc();
    }

    static async load(baseUrl) {
      const base = baseUrl.replace(/\/$/, "");
      const [model, tokSpec] = await Promise.all([
        fetch(base + "/model.json").then((r) => r.json()),
        fetch(base + "/tokenizer.json").then((r) => r.json()),
      ]);
      const buf = await fetch(base + "/weights.bin").then((r) => r.arrayBuffer());
      return new AtlasEngine(model, buf, tokSpec);
    }

    _alloc() {
      const cap = this.maxSeq, d = this.d, S = this.S;
      this.layers = [];
      for (let l = 0; l <= this.nLayers; l++) {
        this.layers.push({
          x: new Float32Array(cap * d),
          u: new Float32Array(cap * d),
          a: new Float32Array(cap * S),
          s: new Float32Array(cap),
          g: new Float32Array(cap * d),
          k: new Float32Array(cap * d),
          v: new Float32Array(cap * d),
          sp: new Float32Array(cap),
          mass: 0,
          sz: new Float32Array(d),
          su: new Float32Array(d),
        });
      }
      this.tmp = {
        c: new Float32Array(2 * d + S + 1),
        qkv: new Float32Array(3 * d),
        q: new Float32Array(d),
        z: new Float32Array(d),
        zn: new Float32Array(d),
        feat: new Float32Array(5 * d + S + 3),
        delta: new Float32Array(2 * d + 1 + S),
        pv: new Float32Array(d),
        dx: new Float32Array(d),
        du: new Float32Array(d),
        da: new Float32Array(S),
        gx: new Float32Array(d),
        gu: new Float32Array(d),
        y: new Float32Array(d),
        h1: new Float32Array(Math.max(this.dff, ...this.cfg.region_dims)),
        rgeo: new Float32Array(d),
        ralpha: new Float32Array(this.R),
        scores: new Float32Array(2 * this.W + 1),
        wmean: new Float32Array(2 * this.W + 1),
      };
      this._wbuf = new Float32Array(this.H * (2 * this.W + 1));
      this._kvDone = new Int32Array(this.nLayers);
      this.ids = new Int32Array(this.maxSeq);
      const pairRank = (this.cfg && this.cfg.pair_rank) | 0;
      this._pairA = new Float32Array(pairRank);
      this._pairB = new Float32Array(pairRank);
      this.n = 0;
    }

    reset() {
      this.n = 0;
      this._kvDone.fill(0);
      for (const L of this.layers) {
        L.mass = 0;
        L.sz.fill(0);
        L.su.fill(0);
        L.sp.fill(0);
      }
    }

    /** Turn one token id into its initial particle (layer 0 input). */
    _ignite(tok, pos) {
      const d = this.d, S = this.S, t = this.t, tmp = this.tmp;
      const out = this.layers[0];
      const e = tok * d;
      const xo = pos * d, ao = pos * S;
      for (let i = 0; i < d; i++) out.x[xo + i] = t.emb[e + i] + t.pos[xo + i];
      const emb = t.emb;
      matvec(emb, e, t.w_u, 0, d, d, tmp.q, 0);
      let nrm = 0;
      for (let i = 0; i < d; i++) {
        out.u[xo + i] = tmp.q[i] + t.b_u[i];
        nrm += out.u[xo + i] * out.u[xo + i];
      }
      const scale = 1 / (Math.sqrt(nrm) + 1e-6);
      for (let i = 0; i < d; i++) out.u[xo + i] *= scale;
      let s = t.b_s[0];
      for (let i = 0; i < d; i++) s += emb[e + i] * t.w_s[i];
      out.s[pos] = s;
      matvec(emb, e, t.w_a, 0, d, S, out.a, ao);
      for (let i = 0; i < S; i++) out.a[ao + i] += t.b_a[i];
      matvec(emb, e, t.w_g, 0, d, d, out.g, xo);
      for (let i = 0; i < d; i++) out.g[xo + i] = sigmoid(out.g[xo + i] + t.b_g[i]);
    }

    /** Cache k/v (and sigma(s)) for every not-yet-processed position. */
    _buildKV(l, causal, nPos) {
      const d = this.d, S = this.S, t = this.t, tmp = this.tmp;
      const lay = this.layers[l];
      const blk = (l / (2 + this.steps)) | 0;
      const p = `b${blk}.`;
      const lnw = t[p + "ln_pre"], lnb = t[p + "ln_pre_b"];
      const c = tmp.c;
      const from = causal ? this._kvDone[l] : 0;
      for (let pos = from; pos < nPos; pos++) {
        const xo = pos * d, ao = pos * S;
        const sp = sigmoid(lay.s[pos]);
        lay.sp[pos] = sp;
        lnorm(lay.x, xo, d, lnw, lnb, tmp.z, 0);
        for (let i = 0; i < d; i++) c[i] = tmp.z[i] * lay.g[xo + i];
        for (let i = 0; i < d; i++) c[d + i] = lay.u[xo + i];
        for (let i = 0; i < S; i++) c[2 * d + i] = lay.a[ao + i];
        c[2 * d + S] = sp;
        matvec(c, 0, t[p + "w_qkv"], 0, 2 * d + S + 1, 3 * d, tmp.qkv, 0);
        for (let i = 0; i < d; i++) lay.k[xo + i] = tmp.qkv[d + i];
        for (let i = 0; i < d; i++) lay.v[xo + i] = tmp.qkv[2 * d + i];
      }
      if (causal) this._kvDone[l] = nPos;
    }

    /** Compute layer l for one position; writes layer l+1's input state. */
    _row(l, pos, causal, nPos) {
      const d = this.d, S = this.S, H = this.H, hd = this.hd, W = this.W;
      const cfg = this.cfg, t = this.t, tmp = this.tmp;
      const lay = this.layers[l], next = this.layers[l + 1];
      const blk = (l / (2 + this.steps)) | 0;
      const within = l % (2 + this.steps);
      const p = `b${blk}.`;
      const xo = pos * d, ao = pos * S;
      const sp = sigmoid(lay.s[pos]);

      if (within === 0) {
        // -- region mixing: nested subspaces of different dimensionality ----
        lnorm(lay.x, xo, d, t[p + "ln_pre"], t[p + "ln_pre_b"], tmp.z, 0);
        matvec(tmp.z, 0, t[p + "w_region"], 0, d, this.R, tmp.ralpha, 0);
        softmaxInPlace(tmp.ralpha, this.R);
        tmp.dx.fill(0);
        for (let r = 0; r < this.R; r++) {
          const dr = cfg.region_dims[r];
          matvec(tmp.z, 0, t[p + `region_in.${r}`], 0, d, dr, tmp.h1, 0);
          geluInPlace(tmp.h1, 0, dr);
          matvec(tmp.h1, 0, t[p + `region_out.${r}`], 0, dr, d, tmp.rgeo, 0);
          const al = tmp.ralpha[r];
          for (let i = 0; i < d; i++) tmp.dx[i] += al * tmp.rgeo[i];
        }
        for (let i = 0; i < d; i++) next.x[xo + i] = lay.x[xo + i] + tmp.dx[i];
        this._carryShared(lay, next, pos);
        return;
      }

      if (within === this.steps + 1) {
        // -- feed-forward mixing -------------------------------------------
        lnorm(lay.x, xo, d, t[p + "ln_post"], t[p + "ln_post_b"], tmp.y, 0);
        matvec(tmp.y, 0, t[p + "w1"], 0, d, this.dff, tmp.h1, 0);
        geluInPlace(tmp.h1, 0, this.dff);
        matvec(tmp.h1, 0, t[p + "w2"], 0, this.dff, d, tmp.dx, 0);
        for (let i = 0; i < d; i++) next.x[xo + i] = lay.x[xo + i] + tmp.dx[i];
        this._carryShared(lay, next, pos);
        return;
      }

      // -- one relaxation step ---------------------------------------------
      const z = tmp.z;
      lnorm(lay.x, xo, d, t[p + "ln_pre"], t[p + "ln_pre_b"], z, 0);
      for (let i = 0; i < d; i++) z[i] *= lay.g[xo + i];
      const c = tmp.c;
      for (let i = 0; i < d; i++) c[i] = z[i];
      for (let i = 0; i < d; i++) c[d + i] = lay.u[xo + i];
      for (let i = 0; i < S; i++) c[2 * d + i] = lay.a[ao + i];
      c[2 * d + S] = sp;
      matvec(c, 0, t[p + "w_qkv"], 0, 2 * d + S + 1, 3 * d, tmp.qkv, 0);
      const q = tmp.qkv; // q occupies [0, d)
      const qs = q.subarray(0, d);

      const j0 = Math.max(0, pos - W);
      const j1 = causal ? pos : Math.min(nPos - 1, pos + W);
      const m = j1 - j0 + 1;
      const scores = tmp.scores;
      const betaU = t[p + "beta_u"], betaS = t[p + "beta_s"], betaA = t[p + "beta_a"];
      const pb = t[p + "pos_bias"];
      const wbuf = this._wbuf;
      const stride = 2 * W + 1;
      const winCols = W + 1;
      const sqrtHd = Math.sqrt(hd), sqrtS = Math.sqrt(S);
      for (let h = 0; h < H; h++) {
        const hoff = h * hd;
        for (let jj = 0; jj < m; jj++) {
          const j = j0 + jj;
          const jo = j * d;
          let sc = 0;
          for (let i = 0; i < hd; i++) sc += qs[hoff + i] * lay.k[jo + hoff + i];
          sc /= sqrtHd;
          let uu = 0;
          for (let i = 0; i < hd; i++) uu += lay.u[xo + hoff + i] * lay.u[jo + hoff + i];
          sc += betaU[h] * uu;
          let aa = 0;
          for (let i = 0; i < S; i++) aa += lay.a[ao + i] * lay.a[j * S + i];
          sc += betaA[h] * (aa / sqrtS);
          sc += betaS[h] * sp * lay.sp[j];
          let dist = pos - j;
          if (dist < 0) dist = -dist;
          if (dist > W) dist = W;
          sc += pb[h * winCols + dist];
          scores[jj] = sc;
        }
        softmaxInPlace(scores, m);
        for (let jj = 0; jj < m; jj++) wbuf[h * stride + jj] = scores[jj];
      }

      const pv = tmp.pv, dxv = tmp.dx, duv = tmp.du, dav = tmp.da, wmean = tmp.wmean;
      pv.fill(0);
      dxv.fill(0);
      duv.fill(0);
      dav.fill(0);
      wmean.fill(0);
      for (let h = 0; h < H; h++) {
        for (let jj = 0; jj < m; jj++) wmean[jj] += wbuf[h * stride + jj] / H;
      }
      const zn = tmp.zn;
      for (let jj = 0; jj < m; jj++) {
        const j = j0 + jj;
        const jo = j * d;
        lnorm(lay.x, jo, d, t[p + "ln_pre"], t[p + "ln_pre_b"], zn, 0);
        for (let i = 0; i < d; i++) zn[i] *= lay.g[jo + i];
        for (let h = 0; h < H; h++) {
          const hoff = h * hd;
          const w = wbuf[h * stride + jj];
          for (let i = 0; i < hd; i++) {
            pv[hoff + i] += w * lay.v[jo + hoff + i];
            dxv[hoff + i] += w * (zn[hoff + i] - z[hoff + i]);
            duv[hoff + i] += w * (lay.u[jo + hoff + i] - lay.u[xo + hoff + i]);
          }
        }
      }
      let dsz = 0;
      for (let jj = 0; jj < m; jj++) {
        const j = j0 + jj;
        const w = wmean[jj];
        dsz += w * (lay.s[j] - lay.s[pos]);
        for (let i = 0; i < S; i++) dav[i] += w * (lay.a[j * S + i] - lay.a[ao + i]);
      }

      // -- mean field -------------------------------------------------------
      const gx = tmp.gx, gu = tmp.gu;
      let pg;
      if (causal) {
        const cm = lay.mass + sp;
        const inv = 1 / cm;
        for (let i = 0; i < d; i++) gx[i] = (lay.sz[i] + sp * z[i]) * inv;
        for (let i = 0; i < d; i++) gu[i] = (lay.su[i] + sp * lay.u[xo + i]) * inv;
        pg = cm / (pos + 1);
      } else {
        const inv = 1 / (lay.mass + 1e-6);
        for (let i = 0; i < d; i++) gx[i] = lay.sz[i] * inv;
        for (let i = 0; i < d; i++) gu[i] = lay.su[i] * inv;
        pg = lay.mass / nPos;
      }

      const feat = tmp.feat;
      let o = 0;
      feat.set(pv, o); o += d;
      feat.set(dxv, o); o += d;
      feat.set(duv, o); o += d;
      feat.set(dav, o); o += S;
      feat[o++] = dsz;
      feat.set(gx, o); o += d;
      feat.set(gu, o); o += d;
      feat[o++] = pg;
      feat[o++] = sp;

      const delta = tmp.delta;
      matvec(feat, 0, t[p + "w_delta"], 0, 5 * d + S + 3, 2 * d + 1 + S, delta, 0);
      // adaptive step sizes from this particle's own state
      const wEta = t[p + "w_eta"], bEta = t[p + "b_eta"];
      let e0 = 0.5, e1 = 0.5, e2 = 0.5, e3 = 0.5;
      if (wEta && bEta) {
        let e00 = 0, e01 = 0, e02 = 0, e03 = 0;
        for (let i = 0; i < d; i++) {
          const zi = z[i], k = i * 4;
          e00 += zi * wEta[k]; e01 += zi * wEta[k + 1];
          e02 += zi * wEta[k + 2]; e03 += zi * wEta[k + 3];
        }
        const kd = d * 4;
        e00 += sp * wEta[kd]; e01 += sp * wEta[kd + 1];
        e02 += sp * wEta[kd + 2]; e03 += sp * wEta[kd + 3];
        const ka = kd + 4;
        for (let i = 0; i < S; i++) {
          const ai = lay.a[ao + i], k = ka + i * 4;
          e00 += ai * wEta[k]; e01 += ai * wEta[k + 1];
          e02 += ai * wEta[k + 2]; e03 += ai * wEta[k + 3];
        }
        e0 = sigmoid(e00 + bEta[0]); e1 = sigmoid(e01 + bEta[1]);
        e2 = sigmoid(e02 + bEta[2]); e3 = sigmoid(e03 + bEta[3]);
      }

      for (let i = 0; i < d; i++) next.x[xo + i] = lay.x[xo + i] + e0 * Math.tanh(delta[i]);
      let nrm = 0;
      const un = tmp.q; // reuse as scratch for the updated direction
      for (let i = 0; i < d; i++) {
        const val = lay.u[xo + i] + e1 * Math.tanh(delta[d + i]);
        un[i] = val;
        nrm += val * val;
      }
      const scale = 1 / (Math.sqrt(nrm) + 1e-6);
      for (let i = 0; i < d; i++) next.u[xo + i] = un[i] * scale;
      let ss = lay.s[pos] + e2 * Math.tanh(delta[2 * d]);
      if (ss < -8) ss = -8;
      else if (ss > 8) ss = 8;
      next.s[pos] = ss;
      for (let i = 0; i < S; i++) next.a[ao + i] = lay.a[ao + i] + e3 * Math.tanh(delta[2 * d + 1 + i]);
      for (let i = 0; i < d; i++) next.g[xo + i] = lay.g[xo + i];

      if (causal) {
        lay.mass += sp;
        for (let i = 0; i < d; i++) lay.sz[i] += sp * z[i];
        for (let i = 0; i < d; i++) lay.su[i] += sp * lay.u[xo + i];
      }
    }

    _carryShared(lay, next, pos) {
      const d = this.d, S = this.S;
      const xo = pos * d, ao = pos * S;
      next.u.set(lay.u.subarray(xo, xo + d), xo);
      next.g.set(lay.g.subarray(xo, xo + d), xo);
      next.a.set(lay.a.subarray(ao, ao + S), ao);
      next.s[pos] = lay.s[pos];
    }

    _fullMass(l) {
      const lay = this.layers[l], d = this.d, t = this.t;
      const blk = (l / (2 + this.steps)) | 0;
      const p = `b${blk}.`;
      lay.mass = 0;
      lay.sz.fill(0);
      lay.su.fill(0);
      for (let pos = 0; pos < this.n; pos++) {
        const sp = lay.sp[pos];
        lay.mass += sp;
        lnorm(lay.x, pos * d, d, t[p + "ln_pre"], t[p + "ln_pre_b"], this.tmp.zn, 0);
        for (let i = 0; i < d; i++) this.tmp.zn[i] *= lay.g[pos * d + i];
        for (let i = 0; i < d; i++) lay.sz[i] += sp * this.tmp.zn[i];
        for (let i = 0; i < d; i++) lay.su[i] += sp * lay.u[pos * d + i];
      }
    }

    _logits(range) {
      const d = this.d, V = this.V, t = this.t;
      const out = [];
      const last = this.layers[this.nLayers];
      const y = this.tmp.y;
      const inv = 1 / Math.sqrt(d);
      for (let pos = range.from; pos < range.to; pos++) {
        lnorm(last.x, pos * d, d, t.ln_out, t.ln_out_b, y, 0);
        const logit = new Float32Array(V);
        for (let v = 0; v < V; v++) {
          let acc = 0;
          const base = v * d;
          for (let i = 0; i < d; i++) acc += y[i] * t.emb[base + i];
          logit[v] = acc * inv;
        }
        const sp = sigmoid(last.s[pos]);
        for (let v = 0; v < V; v++) logit[v] += sp * t.v_topic[v];
        // multi-token relation: low-rank bilinear term over the previous particle
        const R = (this.cfg && this.cfg.pair_rank) | 0;
        if (R > 0 && t.pair_a && t.pair_b && t.pair_c) {
          const pa = this._pairA, pb = this._pairB;
          for (let k = 0; k < R; k++) {
            let acc = 0;
            for (let i = 0; i < d; i++) acc += y[i] * t.pair_a[i * R + k];
            pa[k] = acc;
          }
          const prevId = pos > 0 ? this.ids[pos - 1] : 0;
          const eb = prevId * d;
          for (let k = 0; k < R; k++) {
            let acc = 0;
            for (let i = 0; i < d; i++) acc += t.emb[eb + i] * t.pair_b[i * R + k];
            pb[k] = acc;
          }
          // walk pair_c row by row: the vocabulary axis is contiguous, so this
          // stays cache-friendly instead of striding V floats per access
          for (let k = 0; k < R; k++) {
            const s = pa[k] * pb[k];
            if (s === 0) continue;
            const base = k * V;
            for (let v = 0; v < V; v++) logit[v] += s * t.pair_c[base + v];
          }
        }
        out.push({ pos, logit });
      }
      return out;
    }

    /**
     * Advance the field.
     * @param tokens token ids to append (causal) or the full sequence (full)
     * @param opts   {causal, logitsAll, fresh}
     */
    run(tokens, opts) {
      const { causal = true, logitsAll = false, fresh = true } = opts || {};
      if (fresh) this.reset();
      const start = this.n;
      const L = tokens.length;
      if (start + L > this.maxSeq) throw new Error("context overflow");
      for (let k = 0; k < L; k++) {
        this._ignite(tokens[k], start + k);
        this.ids[start + k] = tokens[k];
      }
      this.n = start + L;
      const nPos = this.n;
      if (!causal) this._kvDone.fill(0);
      for (let l = 0; l < this.nLayers; l++) {
        this._buildKV(l, causal, nPos);
        if (!causal) this._fullMass(l);
        const from = causal ? start : 0;
        for (let pos = from; pos < nPos; pos++) this._row(l, pos, causal, nPos);
      }
      if (logitsAll) return this._logits({ from: 0, to: nPos });
      return this._logits({ from: nPos - 1, to: nPos });
    }

    // ------------------------------------------------------------ sampling
    _sample(logit, temperature, topK, rng) {
      const V = logit.length;
      const scaled = new Float32Array(V);
      const temp = Math.max(temperature, 1e-4);
      for (let v = 0; v < V; v++) scaled[v] = logit[v] / temp;
      if (topK > 0 && topK < V) {
        const idx = Array.from({ length: V }, (_, i) => i);
        idx.sort((a, b) => scaled[b] - scaled[a]);
        const kth = scaled[idx[topK - 1]];
        for (let v = 0; v < V; v++) if (scaled[v] < kth) scaled[v] = -Infinity;
      }
      softmaxInPlace(scaled, V);
      let r = rng();
      for (let v = 0; v < V; v++) {
        r -= scaled[v];
        if (r <= 0) return v;
      }
      return V - 1;
    }

    /**
     * Draft a reply token by token, then let the field repair it (bidirectional
     * self-correction). `onToken` is called with (text, particles) as it goes.
     */
    generate(promptIds, opts) {
      const o = Object.assign(
        { maxNew: 48, temperature: 0.85, topK: 40, eos: null, refinePasses: 1,
          refineThreshold: 0.4, seed: Date.now() % 100000, onToken: null },
        opts || {}
      );
      let state = o.seed >>> 0;
      const rng = () => {
        state = (state * 1664525 + 1013904223) >>> 0;
        return state / 4294967296;
      };
      let out = this.run(promptIds, { causal: true, fresh: true });
      const seq = promptIds.slice();
      const produced = [];
      for (let i = 0; i < o.maxNew; i++) {
        if (!out.length) break;
        const id = this._sample(out[0].logit, o.temperature, o.topK, rng);
        produced.push(id);
        seq.push(id);
        if (o.onToken) o.onToken(this.tok.decode(produced), this.snapshot(), id);
        if (o.eos !== null && id === o.eos) break;
        if (this.n >= this.maxSeq) break;
        out = this.run([id], { causal: true, fresh: false });
      }
      if (o.refinePasses > 0 && produced.length > 2) {
        const fixed = this.refine(seq, promptIds.length, o.refinePasses, o.refineThreshold);
        produced.length = 0;
        for (let i = promptIds.length; i < fixed.length; i++) produced.push(fixed[i]);
      }
      return { ids: seq, reply: produced, text: this.tok.decode(produced) };
    }

    /** Bidirectional repair: re-read the whole reply and fix low-confidence spots. */
    refine(seq, promptLen, passes, threshold) {
      let cur = seq.slice();
      for (let pass = 0; pass < passes; pass++) {
        if (cur.length > this.maxSeq) {
          cur = cur.slice(cur.length - this.maxSeq);
        }
        const offset = seq.length - cur.length;
        const scored = this.run(cur, { causal: false, logitsAll: true, fresh: true });
        let changed = 0;
        for (const { pos, logit } of scored) {
          if (pos < promptLen - offset) continue;
          let best = 0, bestv = -Infinity, sum = 0;
          for (let v = 0; v < logit.length; v++) {
            if (logit[v] > bestv) { bestv = logit[v]; best = v; }
          }
          // softmax probability of the argmax
          for (let v = 0; v < logit.length; v++) sum += Math.exp(logit[v] - bestv);
          const conf = 1 / sum;
          if (conf > threshold && best !== cur[pos]) {
            cur[pos] = best;
            changed++;
          }
        }
        if (!changed) break;
      }
      return cur;
    }

    /** Particle snapshots for the field visualisation. */
    snapshot() {
      const d = this.d, S = this.S;
      const last = this.layers[this.nLayers];
      const proj = this.proj || [];
      const out = [];
      for (let pos = 0; pos < this.n; pos++) {
        let x = 0, y = 0, ux = 0, uy = 0;
        for (let i = 0; i < d; i++) {
          const px = proj[i] ? proj[i][0] : 0;
          const py = proj[i] ? proj[i][1] : 0;
          x += last.x[pos * d + i] * px;
          y += last.x[pos * d + i] * py;
          ux += last.u[pos * d + i] * px;
          uy += last.u[pos * d + i] * py;
        }
        let shape = 0;
        for (let i = 0; i < S; i++) shape += last.a[pos * S + i] * (i % 2 ? -1 : 1);
        let geff = 0;
        for (let i = 0; i < d; i++) geff += last.g[pos * d + i];
        out.push({
          pos, x, y, ux, uy,
          size: sigmoid(last.s[pos]),
          shape: Math.tanh(shape / Math.sqrt(S)),
          gate: geff / d,
        });
      }
      return out;
    }
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { AtlasEngine, Tokenizer };
  global.AtlasEngine = AtlasEngine;
})(typeof globalThis !== "undefined" ? globalThis : this);
