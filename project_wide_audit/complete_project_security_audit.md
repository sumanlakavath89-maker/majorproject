# Complete Project Security & Performance Audit

## 1. Security Findings
| Issue ID | Severity | File & Lines | Finding & Impact | Recommended Fix | Status |
|---|---|---|---|---|---|
| `SEC-001` | **High** | `inference/web_demo.py#L2556,L2628` | **Unbounded Disk Growth / Cleanup Failure:** Windows backslash paths bypass `"outputs/demo_uploads" in str(target_file_path)`, leaving `74.53 MB` (`81` files) in `outputs/demo_uploads/`. Repeated uploads can exhaust disk space. | Check `target_file_path.resolve().parent == upload_dir.resolve()`. | Confirmed |
| `SEC-002` | **Medium** | `inference/web_demo.py#L2453,L2566,L2783` | **Memory Exhaustion / Unbounded Concurrency:** `ThreadingHTTPServer` spawns unbounded threads; each request reads `content_length` (up to `100 MB`) into RAM at once (`self.rfile.read(content_length)`), and malformed `Content-Length` raises `ValueError`. | Use bounded thread pool + streaming multipart parsing + `try/except ValueError`. | Confirmed |
| `SEC-003` | **Medium** | `inference/web_demo.py#L2443,L2551,L2624` | **Internal Error Disclosure:** HTTP `500` responses return `str(err)` / `str(e)` directly to clients (`Inference pipeline error: {str(err)}`), potentially leaking local paths or library internals. | Log full exception server-side and return generic error message to client. | Confirmed |
| `SEC-004` | **Medium** | `external_dataset_evaluation/run_external_evaluation.py#L179`, `inference/predictor.py#L220` | **Untrusted `pickle` Deserialization Risk:** Standard `StandardScaler` / `FeatureTransformPipeline` artifacts use Python `pickle` (`torch.load(..., weights_only=False)`). Safe only for trusted local checkpoints; unsafe if user-supplied checkpoints are ever accepted. | Restrict checkpoint paths to trusted repo directories or migrate scalers to JSON/NPZ + `safetensors`. | Confirmed |
| `SEC-005` | **Low** | `inference/web_demo.py#L2490` | **Path Traversal Mitigation Verified (with edge case):** `Path(raw_fname).name` strips directory traversal, **but** an empty `filename=""` yields `Path("").name == ""`, writing `upload_{pid}_`. | Reject empty `raw_fname` and generate `uuid4` temp filenames. | Confirmed |
| `SEC-006` | **Info** | Whole repo | **No Hardcoded Secrets Found:** No API keys, tokens, or credentials exist in tracked source files. `web_demo.py` binds to `127.0.0.1` only (`host = "127.0.0.1"`), with no authentication or rate limiting (suitable for local demo only). | Keep bound to `127.0.0.1`; add auth/reverse proxy if ever exposed beyond localhost. | Confirmed |

---

## 2. Performance Profile
- **CPU Bottlenecks:** `ViTFeatureExtractor` runs on CPU (`device="cpu"` default in `predictor.py`, `extract_external_features.py`). Extracting `16,576` Celeb-DF frames took **`1h 04m 34s`** on CPU (`task-1599`).
- **Live Request Latency:** `mild_70_30` loads `5` MLP checkpoints in memory (`~5×` small MLP passes, `< 1s` after single-pass ViT+FFT extraction); 8-frame video `/api/predict` completes in `~3–10s` on CPU.
- **Double-Weighting / Repeated I/O:** `web_demo.py#L2517-L2531` runs YuNet + face detection once in `_handle_predict` to check `len(detected_faces) > 1`, then calls `detect_image()` or `detect_group_photo()` which runs YuNet again on the same image.
