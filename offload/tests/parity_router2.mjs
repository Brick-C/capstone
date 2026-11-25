// Compares the JavaScript router2 port with the Python reference on identical landmark streams (tests/make_traces2.py).
// The classifiers return the probabilities the Python run got for ITS input; the script compares the JS features with the Python features,
// and the JS events and buffer outcomes with the Python ones.
// usage: node parity_router2.mjs traces2.json
import fs from 'node:fs';
import {Router2} from '../src/router2.js';

const traces = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const dec = (s, Ctor) => { const b = Buffer.from(s, 'base64'); const u8 = new Uint8Array(b); return new Ctor(u8.buffer, 0, u8.length / Ctor.BYTES_PER_ELEMENT); };
let nStatic = 0, nDyn = 0, maxS = 0, maxD = 0, evMismatch = 0, evTotal = 0, callMismatch = 0, outMismatch = 0, tailNonZero = 0, maxConf = 0;
const maxdiff = (a, b, n) => { let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

for (const [ti, tr] of traces.entries()) {
  const sCalls = tr.calls.static.slice(), dCalls = tr.calls.dynamic.slice();
  const R = dec(tr.right, Float32Array), Lh = dec(tr.left, Float32Array), P = dec(tr.pose, Float32Array);
  const router = new Router2({
    classifyStatic: (feat) => {
      const c = sCalls.shift(); if (!c) { callMismatch++; return new Array(45).fill(0); }
      const f = dec(c.feat, Float32Array); if (f.length !== feat.length) { callMismatch++; return Array.from(dec(c.probs, Float64Array)); }
      maxS = Math.max(maxS, maxdiff(feat, f, f.length)); nStatic++; return Array.from(dec(c.probs, Float64Array));
    },
    classifyDynamic: (seq) => {
      const c = dCalls.shift(); if (!c) { callMismatch++; return new Array(45).fill(0); }
      const f = dec(c.seq, Float32Array);
      if (seq.length !== 122 * 152 || f.length !== c.rows * 152) { callMismatch++; return Array.from(dec(c.probs, Float64Array)); }
      maxD = Math.max(maxD, maxdiff(seq, f, f.length));
      for (let i = f.length; i < seq.length; i++) if (seq[i] !== 0) { tailNonZero++; break; }
      nDyn++; return Array.from(dec(c.probs, Float64Array));
    },
    staticNames: tr.names_static, dynamicNames: tr.names_dynamic, params: tr.params,
  });
  const events = [];
  for (let i = 0; i < tr.n; i++) {
    for (const e of await router.process(R.subarray(63 * i, 63 * i + 63), Lh.subarray(63 * i, 63 * i + 63), P.subarray(24 * i, 24 * i + 24), tr.t[i])) events.push(e);
  }
  evTotal += tr.events.length;
  const same = events.length === tr.events.length && events.every((e, i) => e[0] === tr.events[i][0] && e[1] === tr.events[i][1] && e[3] === tr.events[i][3] && Math.abs(e[2] - tr.events[i][2]) < 1e-9);
  tr.events.forEach((e, i) => { if (events[i]) maxConf = Math.max(maxConf, Math.abs(events[i][2] - e[2])); });
  if (!same) { evMismatch++; console.log(`stream ${ti} (${tr.name}): EVENT MISMATCH\n  python ${JSON.stringify(tr.events)}\n  js     ${JSON.stringify(events)}`); }
  const jsOut = router.log.map((e) => e.outcome);
  if (JSON.stringify(jsOut) !== JSON.stringify(tr.outcomes)) { outMismatch++; console.log(`stream ${ti} (${tr.name}): buffer outcomes differ\n  python ${tr.outcomes}\n  js     ${jsOut}`); }
  if (sCalls.length || dCalls.length) { callMismatch++; console.log(`stream ${ti} (${tr.name}): python made ${sCalls.length} static / ${dCalls.length} dynamic classifier calls that JS did not`); }
}
console.log(`${traces.length} streams | python events ${evTotal} | streams with different events: ${evMismatch} | different buffer outcomes: ${outMismatch} | classifier-call mismatches: ${callMismatch}`);
console.log(`static features compared: ${nStatic} (max abs diff ${maxS.toExponential(2)}) | dynamic sequences compared: ${nDyn} (max abs diff ${maxD.toExponential(2)}, non-zero padding in ${tailNonZero}) | max event confidence diff ${maxConf.toExponential(2)}`);
process.exit(evMismatch || callMismatch || outMismatch || tailNonZero ? 1 : 0);
