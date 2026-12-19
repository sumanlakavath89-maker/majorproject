# Stage 25 — Expanded FF++ Dataset Sampling & Identity-Diversity Readiness Audit

**Scope:** Strictly read-only audit of the official FaceForensics++ v3 `filelist.json` and EU2 mirror availability, using the 5 legacy pairs + 2 downloaded pilot pairs (`7` groups, `14` actors) as the baseline.  
**No videos were downloaded, no features were extracted, and no code or existing artifacts were modified.**

---

## 1. Official `filelist.json` & Baseline Exclusions

- **Official `filelist.json` URL:** `http://kaldir.vc.in.tum.de/faceforensics/v3/misc/filelist.json`
- **Verified Structure:** `500` bidirectional pairs (`1,000` unique actor IDs, `500` mutually disjoint connected components — zero actor overlap across pairs).
- **Baseline Excluded Actors (`14` IDs across `7` existing groups):**
  - Legacy 5 pairs: `183, 253, 469, 481, 585, 599, 672, 720, 866, 878`
  - Pilot 2 pairs: `339, 392, 828, 830`

---

## 2. Selected 40 Additional Non-Overlapping Pairs (`80` Disjoint Actors)

All `40` pairs below have **zero overlap** with the `14` baseline actors and **zero actor reuse** among themselves (forming `40` isolated `identity_group`s, bringing the combined total to `G = 47` groups):

`252_266`, `033_097`, `210_241`, `945_044`, `134_192`, `942_943`, `035_036`, `917_924`, `263_284`, `648_654`, `712_716`, `986_994`, `644_657`, `055_147`, `159_175`, `980_992`, `272_396`, `811_920`, `683_607`, `062_066`, `107_109`, `529_633`, `288_321`, `206_221`, `904_046`, `150_153`, `435_456`, `254_261`, `257_420`, `953_974`, `360_437`, `651_835`, `439_441`, `554_572`, `896_128`, `337_522`, `671_677`, `779_794`, `556_588`, `434_438`

---

## 3. Verified EU2 Availability vs. Estimates

### A. Verified Live HTTP HEAD Probe (First 3 Selected Pairs = `60 / 60` URLs `HTTP 200 OK`)

| Sequence / Method | `c23` Verified (`ok/total`) | `c23` Mean Size (Range) | `c40` Verified (`ok/total`) | `c40` Mean Size (Range) |
| :--- | :---: | :---: | :---: | :---: |
| `original_sequences/youtube` | `6/6` | 1.36 MiB (`0.60–1.78`) | `6/6` | 0.21 MiB (`0.08–0.29`) |
| `manipulated_sequences/Deepfakes` | `6/6` | 1.36 MiB (`0.59–1.78`) | `6/6` | 0.21 MiB (`0.08–0.29`) |
| `manipulated_sequences/Face2Face` | `6/6` | 1.35 MiB (`0.61–1.68`) | `6/6` | 0.21 MiB (`0.08–0.28`) |
| `manipulated_sequences/FaceSwap` | `6/6` | 1.04 MiB (`0.60–1.43`) | `6/6` | 0.16 MiB (`0.08–0.25`) |
| `manipulated_sequences/NeuralTextures` | `6/6` | 0.99 MiB (`0.54–1.40`) | `6/6` | 0.16 MiB (`0.07–0.25`) |

- **Missing/failed HEAD URLs in probe:** `[]` (`0` failures).
- **Unverified URLs:** The remaining `37` pairs (`740` URLs) were not HEAD-probed in this read-only audit; their availability is expected from `filelist.json` and must be verified at download time.

### B. Estimated Storage & Extraction Runtime (40 Pairs)

- **Estimated MP4 Storage (`40` pairs):**
  - `c23` (`400` videos, ~`12.20 MiB/pair`): **~`488 MiB` (`~0.48 GiB`)** *(estimate)*
  - `c40` (`400` videos, ~`1.90 MiB/pair`): **~`76 MiB`** *(estimate)*
  - **Total `c23 + c40` (`800` videos):** **~`564 MiB` (`~0.55 GiB`)** *(estimate)*, plus ~`22 MiB` for `25,600 × 926` `float32` feature cache (well within `249.80 GiB` free on `C:`).
- **Estimated CPU Feature-Extraction Runtime (based on Stage 17 `~1.07 s/frame` on CPU):**
  - `c23` only (`400` videos × `32` frames = `12,800` frames): **~`3.8 hours`** *(estimate)*
  - `c23 + c40` (`800` videos × `32` frames = `25,600` frames): **~`7.6 hours`** *(estimate)*

---

## 4. Face-Scale Diversity (Existing Metadata Only)

Across the existing `7` groups (`N = 896` frames), `bbox_area` spans `11,224` to `119,812 px²` (`p10 = 17,172`, `median = 43,996`, `mean = 51,617`, `p90 = 90,396`). Expanding from `G = 7` to `G = 47` identity groups will add `80` new actors across diverse YouTube framing/resolutions without requiring premature feature extraction.

---

## 5. Proposed Balanced Acquisition Matrix (`40` Pairs × `2` Compressions)

| Category | Videos / Pair / Compression | Total Videos (`40` Pairs, `c23`) | Total Videos (`40` Pairs, `c40`) | Combined (`c23 + c40`) |
| :--- | :---: | ---: | ---: | ---: |
| `original` (`youtube`) | 2 (`A`, `B`) | 80 | 80 | 160 |
| `Deepfakes` | 2 (`A_B`, `B_A`) | 80 | 80 | 160 |
| `Face2Face` | 2 (`A_B`, `B_A`) | 80 | 80 | 160 |
| `FaceSwap` | 2 (`A_B`, `B_A`) | 80 | 80 | 160 |
| `NeuralTextures` | 2 (`A_B`, `B_A`) | 80 | 80 | 160 |
| **Total** | **10** | **400** | **400** | **800** |

---

## 6. Leakage & Class-Balance Risks

1. **Compression-Version Leakage (Critical):** `c23` and `c40` versions of the same video share identical actors, scenes, and frames. Both `c23` and `c40` for a given pair **must** remain in the same `identity_group` fold; never train on `c23` of a pair and test on `c40` of the same pair.
2. **Identity Leakage:** Always split using `identity_group` (`G = 47` groups via `build_identity_disjoint_folds()`), never frame-level or `pair_id`-only splits.
3. **1:4 Real-to-Fake Video Ratio:** Including all 4 manipulation methods per pair produces `2` original vs. `8` manipulated videos per pair (`20%` Real / `80%` Fake). Training must compensate via class weighting (`pos_weight` / `class_weight="balanced"`) or balanced frame sampling.
4. **External Test Isolation:** Keep `Celeb-DF v2` completely excluded from all training, scaling, and threshold selection.
