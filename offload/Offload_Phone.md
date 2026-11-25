# Option B: the Pi streams its camera, the phone recognises

The Pi captures video and serves a web page. A phone browser opens that page and does the recognition (MediaPipe hands and pose, the router, your two classifiers), shows the Bangla word, plays the pre-recorded audio, and sends each confirmed word back to the Pi, which shows it on the OLED and, with `--speaker`, says it on its own speaker (the phone then mutes itself; wiring and setup in `../Hardware.md`). No app to install and no internet needed: the Pi serves everything.

```
Pi Zero 2 W                                        phone (browser)
camera -> JPEG -> /stream  ---- Wi-Fi ---->  MediaPipe wasm -> router -> LiteRT classifiers
OLED   <-  /word (JSON)    <--- Wi-Fi -----  shows Bangla word, plays /audio/NNN.wav, POSTs the word
```

Everything below was built and tested on the laptop (headless Chrome standing in for the phone, a file-playing stand-in for the Pi camera). **Nothing here has run on a real phone or on the Pi's camera yet**; section 3 lists exactly what that leaves open.

---

## 1. Files (`offload/`)

| file | where it runs | purpose |
|---|---|---|
| `pi_web_server.py` | Pi | camera -> JPEG -> `/stream`; serves the web client; `POST /word` -> OLED and, with `--speaker <alsa device>`, the word's clip on the Pi's speaker; `/status` |
| `prepare_web.py` | laptop | builds `web_dist/` (client bundle, wasm runtimes, models, labels, audio, font) |
| `web_dist/` | copied to the Pi | what the Pi serves (64 MB, 110 files) |
| `src/app.js`, `src/detector_worker.js`, `src/detect_common.js`, `web/index.html` | source of the client | stream reader, detector workers, classifiers, UI, audio, OLED posts |
| `src/router2.js` | in the client | the retuned, time-based motion router (default since 2026-10-22); `Router_Retune.md` has its results and limits |
| `src/recognizer.js` | in the client | JavaScript port of the live app's features and of the notebook's own per-frame motion router (`?router=old`) |
| `router2.py`, `ref_recognizer.py` | laptop | the same logic in Python (the retuned router; the notebook's features and router), the references the ports are tested against |
| `deploy/bdsl-server.service` | Pi | systemd unit that starts the server at power-on (OLED, no SSH needed); steps in `../Pi Zero 2W Setup - BdSL Phase 5b Benchmarking v3.md` section 18 |
| `tests/` | laptop | parity, server, speaker (`test_speaker.py`, `serve_fake_aplay.py`), shutdown message on the OLED (`test_shutdown.py`), start-from-boot behaviour and the service file (`test_boot.py`) and end-to-end tests (section 2); `analysis_router.py` (router vs frame rate, legacy vs Tasks, still-hand test), `soak_browser.py` (5-minute slowdown/leak check), `router_*.py` (router tuning and held-out evaluation) |

---

## 2. What was verified, and how

| check | result |
|---|---|
| Browser runs the classifiers like Python | On patched copies of your two `dynamic_range` models, LiteRT.js outputs differ from Python by at most 2.7e-7 (static, 40 inputs) and 1.1e-5 (dynamic, 30 real feature sequences); same top-1 on all |
| Browser MediaPipe vs Python MediaPipe (same lossless frames, 14 frames) | hand landmarks: median difference 1.4e-5 (max 1.2e-4), hand labels identical on 16/16 hands; pose median 1.0e-4 |
| Feature code + notebook router, JavaScript vs Python reference | 90 traces (45 clips with two kinds of padding): all 191 events identical; 1,713 static features exactly equal; 110 dynamic sequences within 4.8e-7 |
| Retuned router (`router2`), JavaScript vs Python | 132 streams (30 to 6 fps with timing jitter, idle, hand approach, repeated sign, wrist-only motion, hand drop-outs, seven parameter sets): all 138 events and every buffer decision identical; 5,511 static features exactly equal; 68 dynamic sequences within 4.8e-7 |
| Pi server | static files, caching (304), byte ranges (iPhones need them for audio), path tricks blocked, POST validation, the OLED call path with Bangla, stream format (byte-exact JPEGs, timestamps 33.3 ms apart) |
| Whole chain, 8 clips (stream -> browser -> router -> audio -> POST) | no frames lost; audio requested = the words announced (8/8); every word reached `/word` (8/8); the JavaScript router made exactly the same decisions as the Python router fed the browser's own landmarks (8/8); events identical to the Python reference in 5/8 clips, same words in 6/8 (the rest differ in borderline decisions that flip with sub-pixel landmark noise) |
| Whole chain with the retuned router (12 clips, each padded with its own first and last frame; then 8 clips padded with an unrelated picture) | no frames lost, audio = the words announced (12/12 and 8/8), every word reached `/word` (12/12 and 8/8), no request outside the Pi, no page error; the JavaScript router made exactly the same decisions as the Python router fed the browser's own landmarks (12/12 and 8/8); events identical to the Python reference in 9/12 and 6/8 clips (landmark noise between the two MediaPipe builds decides the borderline ones). The true dynamic word was announced for 5 of 12 clips in both browser and Python (classifying each whole clip gets 8 of 12); in the second run 3 and 2 of 8 (whole clip 5 of 8). Twelve hand-picked clips are a small sample; the 135-clip replay in section 4b is the better measure |
| Pi speaker path (`tests/test_speaker.py`, with a stand-in for `aplay`) | `POST /word` with `audio: N` plays `NNN.wav` through `aplay -q -D <device>`, scaled by `--volume` (played copy = clip x volume; volume 1.0 plays the original); a new word cuts off the one playing; 12 simultaneous words leave one player alive and every request answered; a missing/invalid `audio`, no file for the number, `aplay` missing or failing, or an exception never breaks the request; clips 0 to 89 map to their own files; the command line refuses a volume outside 0 to 1 and an empty clip folder, warns and keeps serving without `aplay`, and prints the documented start line |
| Whole chain with the Pi speaker (8 clips, `tests/e2e_browser.py --pi-speaker`: real page in headless Chrome, real server started with `--speaker`, `aplay` replaced by a logger) | the Pi played exactly the announced clips, in order, in 8/8 clips; the phone muted itself and showed the note 8/8; it requested no audio 8/8; `/status` counted the spoken words 8/8; every word reached `/word` 8/8 and the JavaScript router == the Python router on the browser's own landmarks 8/8. The ordinary summary line of that run says "audio matches browser events 0/8", which is the expected result for a muted phone. Other jobs shared the CPU during this run: 2 frames were dropped and events matched the Python reference in 5/8 clips; two quiet repeats of the normal 8-clip run with the rebuilt page (no `--pi-speaker`) gave 0 dropped frames, events identical 6/8, audio 8/8, posts 8/8, router parity 8/8, the same as before the audio change |
| Offline | 2-clip run: no request to anything except the Pi server; browser did not block audio |
| JPEG stream cost | whole-clip accuracy on 45 clips: raw 31, JPEG q90 35, q80 34, q70 35, q50 34 (differences are within the noise of 45 clips). Quality 80 = about 13.7 KB/frame = 3.4 Mbit/s at 30 fps |

**Models in the browser (a deliberate change).** The browser cannot run the int8 files: LiteRT.js has no int8 tensors, and the older `tfjs-tflite` runtime gives different outputs on the int8 transformer (up to 128 raw units; a different top-1 on 1 of 4 real clips) and crashes on its `dynamic_range` file. So the page uses your `dynamic_range` models (already validated in your quantisation phase: static 0.7056, dynamic 0.8029; the int8 versions score 0.6845 and 0.8083). Those two files have a variable-batch marker the browser runtime rejects, so `prepare_web.py` writes **copies** with only those 4-byte markers changed (-1 to 1). In Python the copies give bit-identical outputs to your originals. Your original files are only read.

**Hand labels.** MediaPipe's current models label each hand the opposite way from the legacy solution your models were trained with. The client puts the Tasks "Left" hand into the right slot (measured: 970 of 978 hands). Without the swap, dynamic accuracy fell from 0.807 to 0.267.

---

## 3. What is NOT verified (needs your Pi and phone)

- **Pi capture speed.** Capture + JPEG encoding at 30 fps on the Zero 2 W, and the stream over your Wi-Fi. Check `http://<pi-ip>:8080/status`: `capture_fps` should be near 30.
- **Phone speed.** The model was trained on 30 fps video. If the phone processes fewer frames per second, accuracy falls (laptop test of the unchanged model: 0.81 at 30 fps, 0.67 at 15, 0.53 at 10). The retuned router resamples the buffer to 30 fps and keeps working down to about 6 fps in the laptop replay (61 of 135 clips at 6 fps, 88 at 10), but it cannot restore what the model loses. The page shows the achieved rate and warns below 24 fps. Headless Chrome on the laptop took about 91 ms per frame for hands + pose; a phone may be faster or slower, and I have no phone number.
- **The Pi's speaker** (`--speaker`, `../Hardware.md`): never played on real hardware. Open: the sound overlay and card name on your Pi, the wiring, loudness, clicks between clips, the delay from sign to sound.
- **GPU option** (`?gpu=1`): faster on some phones, but I did not compare its landmarks with the CPU path.
- **iPhone/Safari and specific Android phones**, audio playback on a phone, the phone screen staying awake.
- **Hotspot or network setup** (section 5) and the start-at-power-on service: the steps are written (`../Pi Zero 2W Setup - BdSL Phase 5b Benchmarking v3.md` section 18) but have not been run on the Pi.
- **The OLED showing Bangla from the server** on the Pi (the same code is tested on the laptop with a fake display; whether the Pi's Pillow has text shaping is still the one question from before).

---

## 3b. First real-device test (Samsung Galaxy S10, same home Wi-Fi, 2026-10-21)

- Pi: `capture_fps` 27.87 at 640x360, JPEG quality 80, so the Pi's capture and encoding keep up.
- The whole chain worked: stream to the phone, recognition in the phone's browser, Bangla words and sound on the phone, 16 words (3 static, 13 dynamic) posted to the Pi and shown on the OLED.
- The phone processed only **2.4 to 3 frames/s** (it received 3.8 to 5 fps; the page reads the stream only when it is not busy processing). The laptop's headless Chrome took about 91 ms per frame for hands + pose; the S10's CPU path is about four times slower. At about 3 fps the unchanged model scores about 0.2 on dynamic signs (section 2), and the dynamic words seen (for example `biscut` eight times) could not be scored because the intended signs were not recorded. Static signs are unaffected by the frame rate.
- Autofocus failed at server start (`autofocus cycle succeeded: False`), so the centre of the picture was soft. The server now retries up to 3 times; stand in front of the camera when it starts.
- That test was already run with `?gpu=1`, so the S10 stayed at 2.4 to 3 fps with the GPU option (the page did not yet say whether MediaPipe really ran on the GPU; the stats line now does).
- **Parallel workers** (hands and pose in two Web Workers, now the default; `?workers=0` restores the old single-thread path) and **`?poseEvery=2`** were measured on the laptop with identical frames: 68 to 70 ms per frame single-thread, 55 to 61 ms with workers, 53 to 57 ms with workers + pose every 2nd frame. Hands is the long pole, so the gain is only about 1.2 times and pose-every-2 adds nothing measurable. The announced words did not change. These are laptop numbers; I expect a similar proportional gain on the phone (about 3 fps becoming 3.5 to 4), nowhere near the 25 to 30 needed for dynamic signs.
- URL options: `?gpu=1` (GPU; falls back to CPU and says so), `?workers=0`, `?poseEvery=2`. The stats line shows the mode, which delegate is really active, and the per-frame split (hands, pose).

### 3c. Second phone test (new build: parallel workers, autofocus retry) and what I checked afterwards

- Autofocus succeeded on the first attempt. The page processed about **25 frames/s at first, then fell to about 12 and then 5 to 6 fps** over the session. Later runs on the same phone (the `?gpu=1` page and the `?workers=0` page, switched without closing the earlier one) were slower still (under 5 fps). Those runs are confounded: the phone was probably hot by then, and if the earlier page was still open in a background tab it was competing for the CPU.
- Symptoms: after one static and one dynamic word, the page seemed to think the hand was moving when it was still, took long to announce, and kept announcing `poribar` and other dynamic words that were not signed.
- **My page does not leak or slow down by itself:** 5 minutes of continuous streaming in headless Chrome (2,247 frames): time per frame stayed within 49 to 77 ms with no steady climb, and Chrome's memory stayed flat at about 980 to 1,000 MiB after warm-up. The fall from 25 to 5 fps is therefore more likely the phone (heat or power saving) or the input starving than my page, but I could not measure the phone. Phone reviews I found show only about a 10% sustained-load drop for an S10, far less than 5 times, so heat alone may not explain it. The stats line shows what to look at next: if hands/pose milliseconds rise over time, the CPU is slowing down; if they stay low while "receiving" falls, the stream is starving.
- **The router is frame-rate sensitive, which matches the symptoms.** Same 45 clips, every k-th frame, real timestamps, tasks landmarks: 30 fps: 58% of frames flagged as moving, 13/45 right words, 17 clips with no announcement. 15 fps: 79%, 7/45, 26 with none. 10 fps: 87%, 1/45, 40 with none. 6 fps: 91%, **0/45, no announcement in any clip**. At low frame rates the router's per-frame motion threshold is crossed by almost every frame, so a sign never ends.
- **The phone's newer MediaPipe is not the cause.** The same clips through the legacy MediaPipe (what your notebook uses) and the Tasks path (what the browser uses) give the same router result: 13/45 truth announced both ways; motion score median 0.0140 vs 0.0142; frames flagged moving 56.7% vs 58.0%.
- **The model always answers confidently.** Fed 45 hands held perfectly still, the dynamic model named a word every time, with a median confidence of 0.94 (`choclate` 13 times, `aaple` 9, `poribar` only 3). It has no "none of these" answer, so the 0.4 confidence floor cannot reject non-signs, and any posture it sees repeatedly can produce the same wrong word again and again.

### 3d. Third phone test (2026-10-27: router2 build, CPU path, one tab, fresh browser)

Recorded here on 2026-11-12 (these figures were reported in the session and used in `PI_Measurement.md` section 14, but were not written into this file before).

- The page **received about 24 frames/s and processed 7.2 to 7.5 frames/s, steady** over a run of about 5 minutes (hands about 127 ms and pose about 122 ms per frame in the two workers); the rest of the frames were dropped by design. No 25-to-5 slowdown this time.
- 14 words were posted to the Pi (6 static, 8 dynamic). You saw dynamic signs recognised less well than static ones, and some dynamic signs announced nothing. **You did not note which signs you performed**, so live accuracy was not measured.
- Replay of the 135 held-out clips at that rate (frames kept at about 7.4 fps with 15 % timing jitter, 4 random seeds): `router2` announced the true word for **74 to 88 of 135** (about 55 to 65 %) and stayed silent on 20 to 36 clips; the notebook's router managed 1 to 2 of 135. At 30 fps `router2` gets 97 of 135 (section 4b). The replay thins recorded frames; it does not model the phone's real, uneven hand tracking at that rate.
- Why a dynamic sign can stay silent (router rules, `router2.js`): shorter than 0.6 s or fewer than 5 frames (the frame count is what bites at 7 fps), hand present in fewer than 15 % of the frames, a hand that only moved into a static pose (0.7 or more), confidence below 0.7 or margin below 0.15, or the same word again within 3 s. The page does not show which rule fired; a `?debug=1` readout was proposed and is not built.

---

## 4. A finding that limited dynamic accuracy, and the retuned router (2026-10-22)

**Update:** the retuned time-based router (`router2`, section 4b) replaces the notebook's router on the phone page. The numbers below are for the notebook's router, which is still in your notebook; `?router=old` runs it on the phone for comparison.

I replayed 45 test clips (one per word) through your notebook's motion router (the same logic, ported verbatim), with MediaPipe landmarks and the `dynamic_range` model.

| | clips |
|---|---|
| Whole clip classified in one go (no router) | 37 / 45 correct |
| Through the router: the true word was announced | **13 / 45** (12 / 45 with a different padding) |
| Clips where the router announced no dynamic word at all | 17 / 45 |
| Dynamic announcements made, and how many were wrong | 39, of which 24 wrong |
| Static words confirmed by mistake during a dynamic sign | 15 |

So the router, not the model or the phone, is the weakest link in this replay. It splits signs into several buffers or discards them, and it fires static words during dynamic signs. This is a replay of dataset clips, not your own live signing, so live results may differ. The same router logic is in your notebook app, so that app would behave the same way on the same input.

### 4b. The retuned router

Every limit is in seconds or shoulder-widths per second (so neither the frame rate nor how big the signer looks changes what "moving" and "stopped" mean), with start/stop hysteresis, a 0.45 s stop dwell, a 0.4 s pre-roll, a hand-presence limit of 0.15, no straightness gate, the buffer resampled to the model's 30 fps, and a gate that rejects a hand simply moving into one static pose. It was searched on the validation and training clips and then scored on the 135 test clips (signers not used for tuning). Same words, dataset replay:

| | notebook router | retuned router |
|---|---|---|
| Whole clip classified in one go (the ceiling) | 110 / 135 | 110 / 135 |
| True word announced, 135 held-out clips | 39 (29%) | **97 (72%)** |
| Wrong dynamic announcements | 77 | 24 |
| The 45-clip set above (ceiling 37/45) | 13 | **34** |
| False dynamic word, hand held still (90 streams) | 12 | 0 |
| False dynamic word, hand rising into a pose (90 + 90 streams) | 11 + 15 | 3 + 1 |
| True word announced at 15 / 10 / 6 fps | 55 / 33 / 0 | 93 / 88 / 61 |

Costs: the word appears about 0.4 s after the sign ends; the same dynamic word is not announced twice within 3 s; signs under 0.6 s are ignored. Not shown by a replay: how it behaves with a real person idling, scratching, lowering an arm. Details, the ablation of each ingredient, and the limits: `Router_Retune.md`. The model still loses accuracy when the phone processes few frames per second (the router now copes, the model does not); that limit is unchanged.

---

## 5. Steps

**On the laptop (once, and again after any change):**
1. `pip install tflite flatbuffers` (needed only to write the batch-fixed model copies), and have Node.js installed.
2. `python prepare_web.py --project C:/Projects/copy-capstone --out web_dist` (downloads the two MediaPipe model bundles on the first run).
3. Copy to the Pi (from PowerShell, with the Pi's address):
```powershell
scp -r C:\Projects\Capstone\offload\web_dist hanaf1bro@192.168.0.106:~/bdsl/

scp -r C:\Projects\Capstone\offload\pi_web_server.py hanaf1bro@192.168.0.106:~/bdsl/

scp -r C:\Projects\Capstone\pi_scripts\live_static_demo.py hanaf1bro@192.168.0.106:~/bdsl/
```

**On the Pi:**
```bash
cd ~/bdsl && source ~/bdsl-env/bin/activate && sudo swapoff -a
python pi_web_server.py --root web_dist --rotate180 --oled --oled-bangla
```
It prints the address to open and shows it on the OLED. Drop `--oled` if no OLED is connected. While no word has arrived the OLED address line follows the network (Wi-Fi or hotspot that comes up after the program started, a changed address). If the camera cannot be opened the OLED says `Camera error` and the program exits with an error (so the boot service restarts it).

**Start at power-on, no SSH:** `deploy/bdsl-server.service` runs exactly the command above as a service; install steps are in section 18 of `../Pi Zero 2W Setup - BdSL Phase 5b Benchmarking v3.md`. While the service runs it owns the camera, so run `sudo systemctl stop bdsl-server` before starting the server by hand.

**With the amplifier and speaker** (after the wiring and the `config.txt` step in `../Hardware.md`; find the device name with `aplay -l`):
```bash
python pi_web_server.py --root web_dist --rotate180 --oled --oled-bangla --speaker plughw:CARD=<name>,DEV=0 --volume 0.3
```
Copy the changed `pi_web_server.py`, `web_dist/app.js` and `web_dist/index.html` first. Reload the page and tap Start: it says the words are played on the Pi and ticks "mute". `/status` shows `speaker` and `words_spoken`. Test it first from a laptop browser: `http://<pi-ip>:8080/stream` should show live video, and `http://<pi-ip>:8080/status` should show `capture_fps` near 30.

**Network (pick one; none of these has been tested on your Pi):**
- *Same home Wi-Fi (easiest first test):* put the phone on the same Wi-Fi as the Pi and open `http://<pi-address>:8080/` (the OLED shows the address; or run `hostname -I` on the Pi). If it does not load, the router may have client/AP isolation switched on.
- *Phone hotspot:* switch on the phone's hotspot (Android: Settings > Network & internet > Hotspot & tethering; choose the 2.4 GHz band if offered, because the Zero 2 W has no 5 GHz; on an iPhone turn on "Maximize Compatibility"). Save it on the Pi without switching now: `sudo nmcli connection add type wifi ifname wlan0 con-name phone-hotspot ssid "PHONE_NAME" wifi-sec.key-mgmt wpa-psk wifi-sec.psk "PHONE_PASSWORD"`. Away from home the Pi joins it at boot. Open `http://<pi-address>:8080/` on the phone.
- *Pi as the hotspot:* create a saved hotspot that does NOT start automatically, so a reboot always returns the Pi to your home Wi-Fi: `sudo nmcli connection add type wifi ifname wlan0 con-name BdSL-AP autoconnect no ssid BdSL 802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared wifi-sec.key-mgmt wpa-psk wifi-sec.psk "choose-a-password"` (at least 8 characters). Start it with `sudo nmcli connection up BdSL-AP`: **this ends your SSH session**, and power-cycling the Pi undoes it. Join `BdSL` from the phone, stay connected when Android says there is no internet, and open `http://10.42.0.1:8080/`. If the page will not load, try turning off the phone's mobile data (some Android versions route around a Wi-Fi without internet). The full procedure (test by hand first, then make the Pi start the hotspot by itself when its usual Wi-Fi is not in range) is section 18 of `../Pi Zero 2W Setup - BdSL Phase 5b Benchmarking v3.md`. Not yet run on the Pi.

**On the phone:** open the address, tap Start (the first start downloads about 40 MB from the Pi), then sign. Turn off automatic screen-off while testing. Plain `http` pages cannot keep the screen awake themselves.

---

## 6. If something goes wrong

| symptom | likely cause |
|---|---|
| page loads but "error" appears after Start | a wasm or model file did not load: open `/models/hand_landmarker.task` in the browser, it should download |
| black or no video | `capture_fps` is 0 in `/status`: camera not started (check `rpicam-hello --list-cameras`) |
| "processing fewer than 24 frames per second" | the phone is too slow for the model's 30 fps training rate: try `?gpu=1`, close other tabs, or a faster phone |
| no sound on the phone | tap Start again (browsers need a tap before playing), check the phone is not on silent; if the Pi has `--speaker`, the page muted itself on purpose (untick mute) |
| no sound from the Pi's speaker | `../Hardware.md` section 6 (card not listed, device name, SD pad, volume) |
| the OLED says `no network address yet` and stays so | the Pi has no IPv4 address: check the Wi-Fi or the hotspot (`nmcli connection show --active`); the line updates by itself within about 5 s of an address appearing |
| the OLED says `Camera error` / `restarting` | the camera could not be opened (ribbon cable, another program holding it: `sudo systemctl stop bdsl-server` if you started the server by hand, or the reverse); `journalctl -u bdsl-server -n 30` shows the reason |
| words appear but the OLED stays blank | the Pi printed `OLED not available` at start, or `word from phone` lines are missing (phone cannot reach the Pi) |
