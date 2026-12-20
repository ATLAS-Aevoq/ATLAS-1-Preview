/* Compare the JS engine against the PyTorch reference written by parity.py. */
const fs = require("fs");
const path = require("path");
const { AtlasEngine } = require(path.join(__dirname, "..", "docs", "atlas-engine.js"));

const dir = process.argv[2] || "/tmp/atlas_parity";
const ref = JSON.parse(fs.readFileSync(path.join(dir, "ref.json"), "utf8"));
const model = JSON.parse(fs.readFileSync(path.join(dir, "model", "model.json"), "utf8"));
const tokSpec = JSON.parse(fs.readFileSync(path.join(dir, "model", "tokenizer.json"), "utf8"));
const wbuf = fs.readFileSync(path.join(dir, "model", "weights.bin"));
const weights = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);

const engine = new AtlasEngine(model, weights, tokSpec);
let failures = 0;

function cmp(label, gotList, wantList, tol) {
  let maxDiff = 0, at = -1;
  for (let p = 0; p < wantList.length; p++) {
    const a = gotList[p], b = wantList[p];
    for (let v = 0; v < b.length; v++) {
      const diff = Math.abs(a[v] - b[v]);
      if (diff > maxDiff) { maxDiff = diff; at = `${p}:${v}`; }
    }
  }
  const ok = maxDiff <= tol;
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"} ${label}: max|diff|=${maxDiff.toExponential(3)} at ${at}`);
}

// 1. full causal forward
let out = engine.run(ref.ids, { causal: true, logitsAll: true, fresh: true });
cmp("causal logits (all positions)", out.map((o) => o.logit), ref.causal, ref.tolerance);

// 2. bidirectional forward
out = engine.run(ref.ids, { causal: false, logitsAll: true, fresh: true });
cmp("bidirectional logits", out.map((o) => o.logit), ref.bidir, ref.tolerance);

// 3. incremental decoding must match the full forward exactly
const split = Math.max(1, ref.ids.length - 5);
const pre = engine.run(ref.ids.slice(0, split), { causal: true, fresh: true });
let last = pre[0].logit;
const inc = [last];
for (let i = split; i < ref.ids.length; i++) {
  const r = engine.run([ref.ids[i]], { causal: true, fresh: false });
  inc.push(r[0].logit);
}
cmp("incremental decode matches batch", inc, ref.causal.slice(split - 1), ref.tolerance);

// 4. tokenizer parity
for (const c of ref.tokenizer) {
  const got = engine.tok.encode(c.text);
  const same = got.length === c.ids.length && got.every((v, i) => v === c.ids[i]);
  if (!same) {
    failures++;
    console.log(`FAIL tokenizer ${JSON.stringify(c.text)}\n  js: ${got.join(",")}\n  py: ${c.ids.join(",")}`);
  } else {
    console.log(`PASS tokenizer ${JSON.stringify(c.text).slice(0, 40)}`);
  }
}

// 5. round trip
const back = engine.tok.decode(engine.tok.encode("Paris is the capital of France."));
if (back !== "Paris is the capital of France.") {
  failures++;
  console.log(`FAIL decode round trip: ${JSON.stringify(back)}`);
} else {
  console.log("PASS decode round trip");
}

if (failures) {
  console.log(`${failures} failure(s)`);
  process.exit(1);
}
console.log("all parity checks passed");
