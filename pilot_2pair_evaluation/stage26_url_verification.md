# Stage 26 — Complete Read-Only EU2 URL Availability Verification (40 Pairs, 800 URLs)

**Status:** **PASS — 800 / 800 Verified `HTTP 200 OK`**  
**Execution:** Strictly read-only HTTP `HEAD` requests (`elapsed = 112.28 s`). No videos were downloaded, no features were extracted, and no code or existing artifacts were modified.

---

## 1. Machine-Readable Audit Artifacts

- [stage26_url_audit.csv](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/stage26_url_audit.csv) — Per-URL `pair_id`, `method`, `compression`, zero-padded `video_id`, `http_status`, `content_length_bytes`, `error`, and `url` (`800` rows).
- [stage26_url_audit_summary.json](file:///c:/Users/suman/OneDrive/Desktop/major/DeepfakeDetection/pilot_2pair_evaluation/stage26_url_audit_summary.json) — Aggregated counts and byte totals by method and compression.

---

## 2. Verification Summary

| Check | Verified Result |
| :--- | :---: |
| Total expected URLs checked | **800** (`40` pairs × `5` categories × `2` compressions × `2` directions/originals) |
| Unique URLs | **800** (`0` duplicates) |
| `HTTP 200 OK` responses | **800 / 800 (100%)** |
| Missing / failed URLs | **0** |
| Unexpected sizes (`<= 0`, `< 50 KB` c23, `< 10 KB` c40) | **0** |
| Leading-zero preservation | Verified (`033`, `097`, `044`, `035`, `036`, `055`, `062`, `066`, `046`, `128`) |
| **Total Verified Download Size** | **`699.67 MiB` (`0.683 GiB`)** |

---

## 3. Verified Download Size by Method & Compression

| Category | Compression | Verified (`ok/total`) | Total Size (MiB) | Min Video (MiB) | Max Video (MiB) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `original` (`youtube`) | `c23` | `80 / 80` | 131.60 | 0.486 | 4.964 |
| `Deepfakes` | `c23` | `80 / 80` | 136.17 | 0.482 | 5.186 |
| `Face2Face` | `c23` | `80 / 80` | 134.25 | 0.407 | 5.338 |
| `FaceSwap` | `c23` | `80 / 80` | 109.77 | 0.443 | 4.097 |
| `NeuralTextures` | `c23` | `80 / 80` | 102.34 | 0.402 | 3.791 |
| **Subtotal `c23`** | **`c23`** | **`400 / 400`** | **614.13** | **0.402** | **5.338** |
| `original` (`youtube`) | `c40` | `80 / 80` | 18.57 | 0.066 | 0.825 |
| `Deepfakes` | `c40` | `80 / 80` | 18.82 | 0.068 | 0.840 |
| `Face2Face` | `c40` | `80 / 80` | 18.71 | 0.052 | 0.785 |
| `FaceSwap` | `c40` | `80 / 80` | 15.01 | 0.053 | 0.591 |
| `NeuralTextures` | `c40` | `80 / 80` | 14.43 | 0.051 | 0.564 |
| **Subtotal `c40`** | **`c40`** | **`400 / 400`** | **85.54** | **0.051** | **0.840** |
| **Grand Total** | **`c23 + c40`** | **`800 / 800`** | **699.67** (`0.683 GiB`) | **0.051** | **5.338** |

---

## 4. Verified vs. Estimated Comparison

- **Stage 25 Estimate (from 3-pair sample):** `~564 MiB` (`c23`: `~488 MiB`, `c40`: `~76 MiB`).
- **Stage 26 Verified (`Content-Length` across all 800 URLs):** **`699.67 MiB`** (`c23`: `614.13 MiB`, `c40`: `85.54 MiB`) — `+24.1%` higher due to longer clips (`up to 5.34 MiB`) in pairs beyond the first 3.
- **Unverified at HTTP-HEAD stage:** Actual MP4 stream decodability and SHA-256 integrity (which can only be verified after download).
