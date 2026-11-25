// One MediaPipe detector (hands OR pose) in its own Web Worker, so the two run in parallel on different CPU cores.
// Protocol (every message carries an id that the reply echoes):
//   {id, type:'init', kind:'hands'|'pose', delegate:'CPU'|'GPU', wasm, model}  ->  {id, ok:true, delegate}
//   {id, type:'frame', jpeg:ArrayBuffer, ts:ms}                                  ->  {id, ok:true, result, ms}   (decode + detect time in ms)
import {FilesetResolver} from '@mediapipe/tasks-vision';
import {makeHands, makePose, compactHands, compactPose} from './detect_common.js';

let landmarker = null, kind = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      kind = m.kind;
      const fileset = await FilesetResolver.forVisionTasks(m.wasm);
      const r = await (kind === 'hands' ? makeHands : makePose)(fileset, m.delegate, m.model);
      landmarker = r.landmarker;
      self.postMessage({id: m.id, ok: true, delegate: r.delegate});
    } else if (m.type === 'frame') {
      const t0 = performance.now();
      const bmp = await createImageBitmap(new Blob([m.jpeg], {type: 'image/jpeg'}));
      const raw = landmarker.detectForVideo(bmp, m.ts);
      bmp.close();
      self.postMessage({id: m.id, ok: true, result: kind === 'hands' ? compactHands(raw) : compactPose(raw), ms: performance.now() - t0});
    }
  } catch (err) {
    self.postMessage({id: m.id, ok: false, message: String(err && err.message || err)});
  }
};
