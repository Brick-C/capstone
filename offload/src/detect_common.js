// Shared by the page (inline mode) and the detector workers: creating the MediaPipe landmarkers and turning their results into plain arrays.
import {HandLandmarker, PoseLandmarker} from '@mediapipe/tasks-vision';

// GPU first if asked; if the GPU delegate cannot start on this device, fall back to CPU and say so (the caller shows which one is active).
async function withFallback(make, delegate) {
  try { return {landmarker: await make(delegate), delegate}; }
  catch (e) {
    if (delegate === 'CPU') throw e;
    return {landmarker: await make('CPU'), delegate: 'CPU (GPU failed: ' + String(e && e.message || e).slice(0, 80) + ')'};
  }
}

export function makeHands(fileset, delegate, modelPath) {
  return withFallback((d) => HandLandmarker.createFromOptions(fileset, {
    baseOptions: {modelAssetPath: modelPath, delegate: d}, runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5}), delegate);
}

export function makePose(fileset, delegate, modelPath) {
  return withFallback((d) => PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {modelAssetPath: modelPath, delegate: d}, runningMode: 'VIDEO',
    minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5}), delegate);
}

// HandLandmarkerResult -> {landmarks: [[63 numbers] per hand], handed: ['Left'|'Right' per hand]}
export function compactHands(h) {
  return {
    landmarks: h.landmarks.map((l) => { const a = new Array(63); for (let i = 0; i < 21; i++) { a[3 * i] = l[i].x; a[3 * i + 1] = l[i].y; a[3 * i + 2] = l[i].z; } return a; }),
    handed: h.handedness.map((x) => x[0].categoryName),
  };
}

// PoseLandmarkerResult -> 24 numbers (landmarks 11..16 x [x,y,z,visibility]) or null when no pose was found
export function compactPose(p) {
  if (!p.landmarks.length) return null;
  const lm = p.landmarks[0], a = [];
  for (let k = 11; k <= 16; k++) a.push(lm[k].x, lm[k].y, lm[k].z, lm[k].visibility);
  return a;
}

// MediaPipe Tasks labels each hand the OPPOSITE way to the legacy Hands solution the models were trained with:
// Tasks 'Left' goes into the right slot (measured: 970 of 978 hands).
export function slotsFrom(hc, pc) {
  let right = new Array(63).fill(0), left = new Array(63).fill(0);
  hc.landmarks.forEach((flat, i) => { if (hc.handed[i] === 'Left') right = flat; else left = flat; });
  return {right, left, pose: pc || new Array(24).fill(0)};
}
