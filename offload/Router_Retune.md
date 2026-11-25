# Retuned motion router (router2): what changed, what it scores, what it does not prove

The motion router decides when a dynamic sign starts and ends and hands that stretch of frames to the dynamic model. The notebook's router (`05_Fusion_Live_Test_v7`) counts **frames** (8-frame window, 6 still frames to stop, 0.010 motion per frame), so it only behaves as designed at 30 fps and splits or discards most signs. `router2` expresses every limit in **seconds** or in **shoulder-widths per second**, and was tuned on the laptop against your dataset clips.

Everything here is a replay of dataset clips (MediaPipe Tasks landmarks cached from the videos), not live signing. All numbers: `tests/router_final_eval.py`, `tests/router_test_report.py`, `tests/router_scale.py`.

## 1. Result

Held-out clips: the 135 test-split clips (3 per word, signers not used for tuning). Tuning used 225 val + train clips and synthetic idle / approach streams only. Each clip is padded with its own first and last frame (0.5 s / 1.0 s), as a person would hold still before and after a sign.

| | notebook router | router2 |
|---|---|---|
| **Whole clip classified in one go (no router) = ceiling** | 110 / 135 (81.5%) | same |
| True word announced | 39 / 135 (29%) | **97 / 135 (72%)** |
| Only the true word announced (no wrong extra) | 29 | 94 |
| Clips with no dynamic announcement | 47 | 17 |
| Dynamic announcements / of which wrong | 119 / 77 (precision 35%) | 121 / 24 (precision 80%) |
| Median announcement time after the sign ends | -0.83 s (it fires in the middle of the sign) | +0.40 s |

The earlier 45-clip baseline (`tests/make_traces.py`, one clip per word, seed 21; whole clip 37/45) reproduces exactly: notebook router 13/45, **router2 34/45** (34 clean, 5 silent, 6 wrong announcements). That set lies inside the test split, but I had looked at those 45 clips with the old router while diagnosing it, so the 135-clip result is the cleaner held-out figure. On the tuning clips router2 scored 173/225 (77%); held out 72%, so there is little sign of over-fitting.

**Landmarks as the Pi stream delivers them.** The same 135 clips with the frames first resized to 640 px wide and JPEG-compressed at quality 80 (the stream's format) before MediaPipe: whole-clip ceiling 112/135 (83.0%), notebook router 38, **router2 101 (75%)**; at 15 / 10 / 6 fps router2 96 / 91 / 61 (notebook 54 / 29 / 0). So the result does not depend on the raw-video landmarks used for tuning.

**Fresh negatives** (a new noise seed and different pictures from the tuning ones; 90 sequences each):

| | notebook router | router2 |
|---|---|---|
| Hand held still, false dynamic word | 12 / 90 | **0 / 90** |
| Hand rising from below into a static pose | 11 / 90 | 3 / 90 |
| Hand entering from the side | 15 / 90 | 1 / 90 |
| Static sign announced correctly while held | 82 / 90 | 81 / 90 |

**Frame rate** (frame times are real times with 15% timing jitter; dynamic hits out of 135):

| fps | 30 | 20 | 15 | 12 | 10 | 8 | 6 |
|---|---|---|---|---|---|---|---|
| notebook router | 39 | 49 | 55 | 56 | 33 | 4 | 0 |
| router2 | 97 | 95 | 93 | 91 | 88 | 85 | 61 |
| router2 without resampling to 30 fps | 97 | 88 | 77 | 65 | 58 | 48 | 30 |

False dynamic words on idle streams stay at 0/90 from 30 down to 6 fps; hand-rising false triggers stay at 2 to 4 of 90.

**How big the signer looks** (camera lens, distance). Landmarks of the 135 held-out clips shrunk or enlarged about the picture centre (x, y and depth; the classifier is unaffected by this, only the router can change). Dynamic hits out of 135:

| picture scale | 1.4 (closer) | 1.0 | 0.8 | 0.6 | 0.5 | 0.4 (farther) |
|---|---|---|---|---|---|---|
| notebook router | 49 | 39 | 41 | 35 | 31 | 31 |
| router2 with speeds in picture widths | 101 | 98 | 96 | 86 | 87 | 75 |
| **router2 as shipped (speeds relative to shoulder width)** | 97 | 97 | 97 | 97 | 97 | 97 |

The Pi camera will not show the signer the way your dataset cameras did, so the router measures speed in shoulder-widths (smoothed over 1 s; the reference 0.30 is close to the dataset's median shoulder width, 0.26 on the training clips and 0.30 on the test clips). It costs one hit at scale 1.0 (97 instead of 98). It needs both shoulders in the picture: without them no correction is applied. With shoulders visible and the speed multiplier anywhere from 0.5 to 3, false dynamic words stayed at 0 to 4 of 90 per set (0 to 3 without the correction); at multiplier 3 the correct static word was announced in 74 of 90 streams instead of 81 (landmark jitter does not shrink in this worst-case test). A really distant signer also has noisier landmarks than this test shows.

## 2. What changed (each item is a parameter; `router2.TUNED` / `src/router2.js`)

| change | tuned value | effect on the 135 held-out clips when removed or changed |
|---|---|---|
| **Hand presence needed in a buffer** | 0.15 (was 0.5) | hits 97 -> **53**: the hand is often not detected for long stretches of a sign |
| **Start/stop hysteresis and a stop dwell** (start above 0.30, stop below 0.10 shoulder-widths/s for 0.45 s) | | no hysteresis: clean 94 -> 77, wrong announcements 24 -> 54; dwell 0.2 s: clean 84, wrong 38. This is what stops one sign becoming several fragments |
| **Straightness gate switched off** | was 1.6 | with it on: hits 97 -> 80 (it discarded real signs that arrive as a few fragments), though it removes the hand-rising false triggers (0/180) |
| **Static-pose gate**: a buffer whose hand frames are read as ONE static sign (share x mean confidence >= 0.7) is not a dynamic sign | 0.7 | without it: false triggers on a hand rising into a pose 4 -> **110 / 180**; with it, 6 fewer hits (103 vs 97) |
| **Pre-roll** (0.4 s of frames before the trigger kept) | 0.4 | hits 97 -> 86 |
| Frames without a detected hand stay in the buffer | on | hits 97 -> 93 |
| **Resampled to the 30 fps grid the model was trained on** | on | no change at 30 fps; at 8 fps 85 -> 48 hits (table above) |
| **Speeds relative to shoulder width** | `scale_ref` 0.30 | at the dataset's own scale: 98 -> 97 hits; at smaller picture scales it removes the loss (table above) |
| Motion measured per source (a hand compared only with the same hand, wrist as fallback) | hands + wrists | not a clear win: with the notebook's mixed reference point 99 hits (vs 97) but 79 instead of 81 static signs right |
| Same dynamic word not announced again within 3 s | 3.0 s | clean 94 -> 88 |
| Dynamic confidence floor 0.7 (was 0.4) | 0.7 | at 0.4: 4 more hits (101) but 5 more wrong announcements (29) and 5 instead of 4 false triggers; the extra margin test (0.15) changes nothing at this floor |
| Speed window 0.17 s, `min_duration` 0.6 s, `t_start` 0.07 s | | within +-2 hits on these clips |

Full parameter list with the meaning of each: `DEFAULTS` in `router2.py`. Static signs use the same model and floor (0.5), but "held" is now 6 frames **and** 0.167 s. `scale_ref` was added after the search; it was chosen on the val + train clips only (0.22 to 0.34 tried: 164 / 167 / 173 / 174 of 225 hits, against 169 without it; 0.30 is close to the dataset median and was kept).

## 3. What it does not prove, and the price

- **Dataset replay, not live signing.** Real signers pause, hesitate and start in odd poses. The negatives are a still picture with sensor-like noise (idle) and a detected hand slid into view (approach), not a person scratching their nose or lowering an arm. **The real false-trigger rate is unknown until idle behaviour is recorded.**
- **The model is unchanged and has no "none" class.** The router's gates are the only protection from a non-sign. A hand rising into a pose that is not a static sign is still read as a dynamic word if the model happens to be confident.
- **About 0.4 s of delay** after the sign ends (the stop dwell), and **no repeat of the same word within 3 s** (a deliberately repeated sign is announced once; it is a hard cutoff, so a repeat at about 3.0 s may or may not be announced). Signs shorter than 0.6 s are ignored.
- Static words are still announced during 19 of the 135 dynamic clips (a transient pose read as a static sign), and 28 before the sign starts (the first frame, held still, is read as a static sign). That counts against the static side, not the dynamic one.
- 97 hits against the ceiling's 110 is 88% of what the unchanged model can do on whole clips. Closing the rest means a better dynamic model, not a better router.
- **Phone and Pi speed are separate problems.** The router now survives 6 to 10 fps, but the model itself loses accuracy at low frame rates (it was trained on 30 fps), and the Pi alone makes about 2.3 fps with hands + pose.

## 4. Where it is used

- Phone page (`offload/web_dist`): router2 is the default. `?router=old` brings back the notebook's router for comparison (stats line shows which).
- JavaScript vs Python: 132 streams (clips at 30 / 15 / 10 / 8 / 6 fps with jitter, idle, approach, repeated signs, wrist-only motion, hand drop-outs, seven other parameter sets): **all events and all buffer decisions identical**, 5,511 static features exactly equal, 68 dynamic sequences within 4.8e-7 (`tests/parity_router2.mjs`).
- Not yet in the notebook or the Pi scripts. To use it in the notebook, `router2.py` + the feature functions (`ref_recognizer.py`) are the starting point.

## 5. How it was tuned (to repeat or extend)

1. `tests/build_cache.py` caches landmarks per clip (val 3/word, train 2/word, test 3/word); `tests/build_idle.py` builds the idle / approach material (seeds 5 and 99).
2. `tests/router_search.py`: 300 random configurations, objective = dynamic score - 0.1 x wrong announcements - 3 x false-trigger rate - static miss rate. `tests/router_refine.py`: greedy refinement of the top three. `tests/router_scale.py sweep` chose `scale_ref` afterwards.
3. `tests/router_final_eval.py tuned ...`, `tests/router_test_report.py` and `tests/router_scale.py test|idle` score the winner on the untouched test clips and the fresh negatives (the ablation above).
