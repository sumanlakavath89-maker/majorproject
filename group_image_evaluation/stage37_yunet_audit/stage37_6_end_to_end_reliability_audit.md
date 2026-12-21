# Stage 37.6 — Complete End-to-End Application Reliability Audit

**Status:** **CONDITIONAL GO** (Strictly Read-Only Audit; Backend/API/CLI/Tests `48/48` PASS, 1 High-Severity Frontend Banner Defect Found for `INSUFFICIENT_EVIDENCE`)

---

## 1. Exact Tests Executed & Results

### A. Automated Unit, Integration & Live HTTP Suites (Post-Stage 37.5)
| Test Suite | Tests | Result | Scope Verified |
|---|---:|---|---|
| `tests.test_stage37_mixed_scale_yunet` | 11 | **11 / 11 OK** | Mixed-scale `0.60 + 0.50` + NMS `0.35`, `0.45` empty-only fallback, `MIN_FACE_DIM = 20`, `ABSTAIN_LOW_RES`, `PARTIAL_ABSTENTION`, `INSUFFICIENT_EVIDENCE`, `NO_FACE_DETECTED`, nullable scores, amber CSS/JS |
| `tests.test_stage11_fixes` | 6 | **6 / 6 OK** | Upload cleanup, concurrent same-filename uploads, multipart boundary parsing, short-video frame dedup, `DEFAULT_YUNET_THRESHOLDS` |
| `tests.test_mild_70_30_integration` | 8 | **8 / 8 OK** | `legacy` & `mild_70_30` parity (`< 1e-6`), 5-fold ensemble, `group_01`–`group_05`, `/api/predict` & `/api/predict-group` |
| `tests.test_inference` (outside sandbox) | 23 | **23 / 23 OK** | Legacy image, video, group (`group_01`–`group_05`), error handling, feature dims, and all 5 `TestWebDemoEndpoints` live HTTP tests (`18.186s`) |
| **Total** | **48** | **48 / 48 OK** | **0 failures, 0 skipped** |

### B. Live End-to-End Diagnostic Audit (`scratch/stage37_6_e2e_audit.py`)
Executed across both `legacy` (`init = 1387.8 ms`) and `mild_70_30` (`init = 1098.5 ms`) through `GroupPhotoDeepfakeDetector.detect_group_photo()` -> `DemoRequestHandler._format_group_result()`:

| Case | `legacy` Latency | `mild_70_30` Latency | `status` | `classification_status` | Counts (`det/cls/abs`) | `prediction` / `group_verdict` |
|---|---:|---:|---|---|---|---|
| `CLASSIFIED` (`group_03_mixed`) | `913.5 ms` | `831.7 ms` | `SUCCESS` | `CLASSIFIED` | `3 / 3 / 0` | `DEEPFAKE` / `DEEPFAKE` (`real=2, fake=1`) |
| `PARTIAL_ABSTENTION` (`nat_group_11`) | `4509.0 ms` | `4597.8 ms` | `SUCCESS` | `PARTIAL_ABSTENTION` | `20 / 19 / 1` | `DEEPFAKE` / `DEEPFAKE` (`legacy: 1R/18F`, `mild: 4R/15F`) |
| `NO_FACE_DETECTED` (`group_05_no_faces`) | `75.2 ms` | `78.8 ms` | `NO_FACE_DETECTED` | `NO_FACE_DETECTED` | `0 / 0 / 0` | `INDETERMINATE` / `INDETERMINATE` |
| `ERROR` (`missing_file`) | `0.5 ms` | `0.5 ms` | `ERROR` | `ERROR` | `0 / 0 / 0` | `INDETERMINATE` / `INDETERMINATE` |
| `INSUFFICIENT_EVIDENCE` (synthetic all `< 20px`) | `1.2 ms` | `1.0 ms` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `1 / 0 / 1` | `INDETERMINATE` / `INSUFFICIENT_EVIDENCE` (`b64_len=4292`) |
| **Video Regression** (`183.mp4`, 4 frames) | `1653.4 ms` | — | `SUCCESS` | — | — | `REAL` |

---

## 2. Complete Workflow Verification

1. **Image upload & validation:** Multipart boundary parsing, temp-directory isolation, cleanup on completion, missing/corrupt/0-byte file rejection (`ERROR`) — **PASS**.
2. **YuNet primary (`0.60`) + mixed-scale secondary (`0.50`):** Recovers `0.50–0.59` background faces even when large faces exist — **PASS**.
3. **Deduplication & fallback:** IoU NMS (`0.35`) removes cross-pass duplicates; `0.45` fallback runs exclusively when combined detections are empty — **PASS**.
4. **Low-resolution `ABSTAIN_LOW_RES`:** Faces below `MIN_FACE_DIM = 20` padded emit explicit `ABSTAIN_LOW_RES` records (`score = None`, `abstained = True`, amber `LOW-RES (ABSTAIN)` box) and are never sent to `predict_face_crop()` — **PASS**.
5. **FFT + ViT classification:** `926`-d feature contract, `legacy` & `mild_70_30` single-extraction-per-crop — **PASS**.
6. **Aggregation & 5 statuses (`CLASSIFIED`, `PARTIAL_ABSTENTION`, `INSUFFICIENT_EVIDENCE`, `NO_FACE_DETECTED`, `ERROR`):** In backend Python & API (`_format_group_result`), no abstained face is counted as `REAL` or `DEEPFAKE`, and `INSUFFICIENT_EVIDENCE` sets `prediction = "INDETERMINATE"` — **PASS (Backend/API)**.
7. **Video inference regression:** `183.mp4` (`1653.4 ms`, `SUCCESS`) and `test_video_inference_on_sample` / `test_predict_sample_video` — **PASS**.

---

## 3. API, Frontend & Performance Findings

- **API Consistency:** All legacy keys and new keys (`detected_face_count`, `classified_face_count`, `abstained_face_count`, `abstention_reasons`, `classification_status`) are consistent across `detect_group_photo()` and `DemoRequestHandler._format_group_result()`. Nullable `score = None` serializes cleanly to JSON `null`.
- **Memory & Latency:**
  - `tracemalloc` Python heap across all 10 group runs + 1 video run: **`1.7 MB` current, `13.9 MB` peak** (no upload or buffer leaks).
  - Latency: `~0.83–0.91 s` for 3-face `group_03_mixed`, `~4.51–4.60 s` for 20-face `nat_group_11` (CPU), `~75–79 ms` for zero-face controls, `~1.65 s` for 4-frame video.

---

## 4. Remaining Defects & Limitations

### Defect Found (NOT Fixed — Awaiting Approval)
1. **DEFECT-01 (High — Frontend Hero Banner Mislabeled on `INSUFFICIENT_EVIDENCE`):**
   - **Location:** `DeepfakeDetection/inference/web_demo.py`, lines `2167–2192` (`displayResults`).
   - **Details:** The frontend JS early-returns only for `data.status === 'ERROR'` and `data.status === 'NO_FACE_DETECTED'`. When the backend returns `status === 'INSUFFICIENT_EVIDENCE'` (`prediction === 'INDETERMINATE'`), `const isFake = data.prediction === 'DEEPFAKE'` evaluates to `false`, causing the **top-level hero verdict banner (`verdict-hero-card`) to display green `'AUTHENTIC / REAL MEDIA'` (`0.0000`)**, contradicting `groupStatVerdict` (`'Verdict: INSUFFICIENT_EVIDENCE'`) and the amber `'ABSTAIN_LOW_RES'` face cards below it.
2. **DEFECT-02 (Low — Direct `detect_group_photo` `ERROR` return):**
   - **Location:** `DeepfakeDetection/inference/group_photo_inference.py`, lines `317–385`.
   - **Details:** Early `ERROR` return dicts omit `classification_status: "ERROR"` and `detected_face_count`/`classified_face_count`/`abstained_face_count` when called directly outside `_format_group_result()`.

### Scientific / Dataset Limitations
- `MIN_FACE_DIM = 20` remains active (candidate `28–32px` floor pending independent non-Stage-33C validation).
- Severe low-light detection (`0/127` manifest images) remains unvalidated.

---

## 5. Final Verdict: **CONDITIONAL GO**

- **Backend, API, CLI, and automated tests (`48/48`) are production/demo-ready.**
- **Condition for unconditional GO:** Fix **DEFECT-01** in `inference/web_demo.py` (`lines 2167–2192`) so `data.status === 'INSUFFICIENT_EVIDENCE' || data.prediction === 'INDETERMINATE'` renders a neutral warning hero banner (`'INSUFFICIENT EVIDENCE / LOW RESOLUTION'`) instead of green `'AUTHENTIC / REAL MEDIA'`, and add a regression test asserting that JS guard.
