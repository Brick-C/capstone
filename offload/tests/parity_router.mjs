// Compares the JavaScript router/feature port with the Python reference on identical landmark traces.
// usage: node parity_router.mjs traces.json
import fs from 'node:fs';
import {Recognizer, buildStaticFeature} from '../src/recognizer.js';

const traces = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let nStatic = 0, nDyn = 0, maxS = 0, maxD = 0, evMismatch = 0, evTotal = 0, callMismatch = 0;
const maxdiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

for (const [ti, tr] of traces.entries()) {
  const sCalls = tr.calls.static.slice(), dCalls = tr.calls.dynamic.slice();
  const rec = new Recognizer({
    classifyStatic: (feat) => {                       // returns the probabilities the Python run got for ITS feature; we compare the features
      const c = sCalls.shift(); if (!c) { callMismatch++; return new Array(45).fill(0); }
      maxS = Math.max(maxS, maxdiff(feat, c.feat)); nStatic++; return c.probs;
    },
    classifyDynamic: (seq) => {
      const c = dCalls.shift(); if (!c) { callMismatch++; return new Array(45).fill(0); }
      if (seq.length !== c.seq.length) { callMismatch++; return c.probs; }
      maxD = Math.max(maxD, maxdiff(seq, c.seq)); nDyn++; return c.probs;
    },
    staticNames: tr.names_static ?? {}, dynamicNames: tr.names_dynamic ?? {},
  });
  const events = [];
  for (const f of tr.frames) for (const e of await rec.process(f.right, f.left, f.pose, f.t)) events.push(e);
  evTotal += tr.events.length;
  const same = events.length === tr.events.length && events.every((e, i) => e[0] === tr.events[i][0] && e[1] === tr.events[i][1] && e[3] === tr.events[i][3] && Math.abs(e[2] - tr.events[i][2]) < 1e-9);
  if (!same) { evMismatch++; console.log(`trace ${ti}: EVENT MISMATCH\n  python ${JSON.stringify(tr.events)}\n  js     ${JSON.stringify(events)}`); }
  if (sCalls.length || dCalls.length) { callMismatch++; console.log(`trace ${ti}: python made ${sCalls.length} static / ${dCalls.length} dynamic classifier calls that JS did not`); }
}
console.log(`${traces.length} traces | python events ${evTotal} | traces with different events: ${evMismatch} | classifier-call count mismatches: ${callMismatch}`);
console.log(`static features compared: ${nStatic} (max abs diff ${maxS.toExponential(2)}) | dynamic sequences compared: ${nDyn} (max abs diff ${maxD.toExponential(2)})`);
process.exit(evMismatch || callMismatch ? 1 : 0);
