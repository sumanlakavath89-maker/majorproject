"""
Video Failure & Probability Calibration Audit.

Investigates frame-level error drivers, aggregation sensitivity (mean vs median
vs 10% trimmed mean), cross-condition probability shifts, pair failure hotspots
(469_481 and 866_878), fold-level validation threshold instability, and frame/crop
quality correlations using frozen artifacts from `video_level_robustness_evaluation/`.

Strict rules:
  - Zero retraining, zero synthetic data, zero modifications to prior artifacts.
  - Zero test-label-based threshold or aggregation selection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AUDIT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AUDIT_DIR.parent
VID_DIR = PROJECT_ROOT / "video_level_robustness_evaluation"
BASE_DIR = PROJECT_ROOT / "independent_pair_evaluation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vit_debiasing_fusion_experiment.run_vit_debiasing_fusion import FeatureTransformPipeline  # noqa: F401
from independent_pair_evaluation.fold_config import APPROVED_FOLDS
from video_level_robustness_evaluation.run_video_level_robustness import (
    AGG_METHODS,
    MODELS,
    VIDEO_CONDITIONS,
    infer_frozen_model_on_frames,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("VideoFailureCalibrationAudit")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    vid_preds = pd.read_csv(VID_DIR / "video_level_predictions.csv")
    extract_audit = pd.read_csv(VID_DIR / "frame_extraction_and_video_audit.csv")

    # 1. Reconstruct exact per-frame OOF probabilities from cached features + frozen models
    fold_map = {fs.test_pair: fs.fold for fs in APPROVED_FOLDS}
    frame_records = []
    for cond in VIDEO_CONDITIONS:
        fdf = pd.read_csv(VID_DIR / "features" / f"video_{cond}_frames.csv")
        X = np.load(VID_DIR / "features" / f"video_{cond}.npz", allow_pickle=True)["X"]
        geom = np.column_stack([
            np.log(np.maximum(fdf["bbox_w"].to_numpy() * fdf["bbox_h"].to_numpy(), 1.0)),
            (fdf["bbox_w"] / np.maximum(fdf["bbox_h"], 1.0)).to_numpy(),
            fdf["face_confidence"].to_numpy(),
        ]).astype(np.float32)

        for mname in MODELS:
            probs = np.zeros(len(fdf), dtype=np.float64)
            folds = fdf["pair_id"].map(fold_map).to_numpy()
            for fs in APPROVED_FOLDS:
                mask = (fdf["pair_id"] == fs.test_pair).to_numpy()
                probs[mask] = infer_frozen_model_on_frames(mname, fs.fold, X[mask], geom[mask])

            sub = fdf.copy()
            sub["model"] = mname
            sub["fold"] = folds
            sub["prob"] = probs
            sub["pred_05"] = (probs >= 0.50).astype(int)
            sub["is_frame_error_05"] = (sub["pred_05"] != sub["true_label"]).astype(int)
            sub["bbox_area"] = sub["bbox_w"] * sub["bbox_h"]
            frame_records.append(sub)

    frames_df = pd.concat(frame_records, ignore_index=True)

    # Merge video-level prediction outcome so we can flag frames contributing to video errors
    vid_merge = vid_preds[[
        "model", "condition", "source_video_id", "prob_mean", "prob_median", "prob_trimmed_mean",
        "pred_mean_fixed_0.50", "pred_median_fixed_0.50", "pred_trimmed_mean_fixed_0.50",
        "thr_mean_youden_val", "thr_mean_shrunk_val", "pred_mean_youden_val", "pred_mean_shrunk_val",
    ]].copy()
    frames_df = frames_df.merge(vid_merge, on=["model", "condition", "source_video_id"], how="left")
    frames_df["video_error_mean_05"] = (frames_df["pred_mean_fixed_0.50"] != frames_df["true_label"]).astype(int)

    # Verify exact parity between recomputed frame mean and video_level_predictions.csv
    recomputed_mean = frames_df.groupby(["model", "condition", "source_video_id"], as_index=False)["prob"].mean()
    chk = recomputed_mean.merge(vid_preds[["model", "condition", "source_video_id", "prob_mean"]], on=["model", "condition", "source_video_id"])
    max_repro_diff = float(np.max(np.abs(chk["prob"] - chk["prob_mean"])))
    logger.info("Frame-to-video mean parity max_abs_diff = %.3e", max_repro_diff)

    frames_df.to_csv(AUDIT_DIR / "frame_level_probabilities.csv", index=False)

    # 2. Per-video frame distribution statistics (Task 1)
    dist_rows = []
    for (m, cond, pid, vid, cls_l, y_t), g in frames_df.groupby(
        ["model", "condition", "pair_id", "source_video_id", "class_label", "true_label"]
    ):
        p = g["prob"].to_numpy()
        med = float(np.median(p))
        mn = float(np.mean(p))
        dist_rows.append({
            "model": m,
            "condition": cond,
            "pair_id": pid,
            "source_video_id": vid,
            "class_label": cls_l,
            "true_label": int(y_t),
            "n_frames": int(len(p)),
            "mean": mn,
            "median": med,
            "std": float(np.std(p, ddof=1)),
            "min": float(np.min(p)),
            "q10": float(np.quantile(p, 0.10)),
            "q25": float(np.quantile(p, 0.25)),
            "q75": float(np.quantile(p, 0.75)),
            "q90": float(np.quantile(p, 0.90)),
            "max": float(np.max(p)),
            "mean_minus_median": mn - med,
            "abs_mean_minus_median": abs(mn - med),
            "n_extreme_dev_ge_025": int(np.sum(np.abs(p - med) >= 0.25)),
            "frac_frames_ge_05": float(np.mean(p >= 0.50)),
            "frame_error_rate_05": float(np.mean(g["is_frame_error_05"])),
            "video_error_mean_05": int(g["video_error_mean_05"].iloc[0]),
        })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(AUDIT_DIR / "video_frame_distribution_stats.csv", index=False)

    # 3. Aggregation comparison (Task 2)
    agg_df = vid_preds.copy()
    agg_df["mean_vs_median_flip_05"] = (agg_df["pred_mean_fixed_0.50"] != agg_df["pred_median_fixed_0.50"]).astype(int)
    agg_df["mean_vs_trim_flip_05"] = (agg_df["pred_mean_fixed_0.50"] != agg_df["pred_trimmed_mean_fixed_0.50"]).astype(int)
    agg_df["median_vs_trim_flip_05"] = (agg_df["pred_median_fixed_0.50"] != agg_df["pred_trimmed_mean_fixed_0.50"]).astype(int)
    agg_df["any_agg_flip_05"] = (
        (agg_df["mean_vs_median_flip_05"] == 1)
        | (agg_df["mean_vs_trim_flip_05"] == 1)
        | (agg_df["median_vs_trim_flip_05"] == 1)
    ).astype(int)
    agg_df.to_csv(AUDIT_DIR / "video_aggregation_comparison.csv", index=False)

    # 4. Per-condition probability shift (Task 3)
    shift_rows = []
    for m in MODELS:
        base_r = vid_preds[(vid_preds["model"] == m) & (vid_preds["condition"] == "original") & (vid_preds["true_label"] == 0)]["prob_mean"].to_numpy()
        base_f = vid_preds[(vid_preds["model"] == m) & (vid_preds["condition"] == "original") & (vid_preds["true_label"] == 1)]["prob_mean"].to_numpy()
        for cond in VIDEO_CONDITIONS:
            sub_r = vid_preds[(vid_preds["model"] == m) & (vid_preds["condition"] == cond) & (vid_preds["true_label"] == 0)]
            sub_f = vid_preds[(vid_preds["model"] == m) & (vid_preds["condition"] == cond) & (vid_preds["true_label"] == 1)]
            pr = sub_r["prob_mean"].to_numpy()
            pf = sub_f["prob_mean"].to_numpy()
            shift_rows.append({
                "model": m,
                "condition": cond,
                "real_mean_prob": float(np.mean(pr)),
                "real_median_prob": float(np.median(pr)),
                "real_std_prob": float(np.std(pr, ddof=1)),
                "delta_real_mean_vs_orig": float(np.mean(pr) - np.mean(base_r)),
                "fake_mean_prob": float(np.mean(pf)),
                "fake_median_prob": float(np.median(pf)),
                "fake_std_prob": float(np.std(pf, ddof=1)),
                "delta_fake_mean_vs_orig": float(np.mean(pf) - np.mean(base_f)),
                "fake_minus_real_mean_gap": float(np.mean(pf) - np.mean(pr)),
                "real_fpr_05": float(np.mean(pr >= 0.50)),
                "fake_fnr_05": float(np.mean(pf < 0.50)),
            })
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(AUDIT_DIR / "per_condition_probability_shift.csv", index=False)

    # 5. Pair-level error audit: frame-level vs video-level (Task 4)
    pair_rows = []
    for m in MODELS:
        for cond in VIDEO_CONDITIONS:
            for pid in sorted(vid_preds["pair_id"].unique()):
                vf = frames_df[(frames_df["model"] == m) & (frames_df["condition"] == cond) & (frames_df["pair_id"] == pid)]
                vv = vid_preds[(vid_preds["model"] == m) & (vid_preds["condition"] == cond) & (vid_preds["pair_id"] == pid)]
                fr_r = vf[vf["true_label"] == 0]
                fr_f = vf[vf["true_label"] == 1]
                vd_r = vv[vv["true_label"] == 0]
                vd_f = vv[vv["true_label"] == 1]
                fp_vids = vd_r[vd_r["pred_mean_fixed_0.50"] == 1]["source_video_id"].tolist()
                fn_vids = vd_f[vd_f["pred_mean_fixed_0.50"] == 0]["source_video_id"].tolist()
                pair_rows.append({
                    "model": m,
                    "condition": cond,
                    "pair_id": pid,
                    "frame_fpr_05": float(np.mean(fr_r["pred_05"] == 1)),
                    "frame_fnr_05": float(np.mean(fr_f["pred_05"] == 0)),
                    "video_fpr_05": float(np.mean(vd_r["pred_mean_fixed_0.50"] == 1)),
                    "video_fnr_05": float(np.mean(vd_f["pred_mean_fixed_0.50"] == 0)),
                    "fp_videos": ",".join(fp_vids),
                    "fn_videos": ",".join(fn_vids),
                })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(AUDIT_DIR / "pair_error_audit.csv", index=False)

    # 6. Threshold audit (Task 5)
    thr_rows = []
    for fs in APPROVED_FOLDS:
        for m in MODELS:
            sub = vid_preds[(vid_preds["model"] == m) & (vid_preds["fold"] == fs.fold) & (vid_preds["condition"] == "original")].iloc[0]
            thr_rows.append({
                "model": m,
                "fold": fs.fold,
                "val_pair": fs.val_pair,
                "test_pair": fs.test_pair,
                "n_val_videos_unique": 4,
                "n_val_real": 2,
                "n_val_fake": 2,
                "n_val_video_cond_points": 16,
                "thr_mean_fixed_0.50": 0.50,
                "thr_mean_youden_val": float(sub["thr_mean_youden_val"]),
                "thr_mean_shrunk_val": float(sub["thr_mean_shrunk_val"]),
                "thr_median_youden_val": float(sub["thr_median_youden_val"]),
                "thr_trimmed_youden_val": float(sub["thr_trimmed_mean_youden_val"]),
            })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(AUDIT_DIR / "threshold_stability_audit.csv", index=False)

    # 7. Frame quality & position audit (Task 6)
    qual_rows = []
    for cond in VIDEO_CONDITIONS:
        sub_c = frames_df[frames_df["condition"] == cond]
        # Geometry stats once per condition (using mild_70_30 slice to avoid 5x duplication)
        g_only = sub_c[sub_c["model"] == "mild_70_30"]
        for m in MODELS:
            sm = sub_c[sub_c["model"] == m]
            p = sm["prob"].to_numpy()
            r_area, p_area = stats.pearsonr(sm["bbox_area"], p)
            r_conf, p_conf = stats.pearsonr(sm["face_confidence"], p)
            r_pos, p_pos = stats.pearsonr(sm["frame_index"], p)
            qual_rows.append({
                "condition": cond,
                "model": m,
                "mean_face_conf": float(g_only["face_confidence"].mean()),
                "min_face_conf": float(g_only["face_confidence"].min()),
                "mean_bbox_area": float(g_only["bbox_area"].mean()),
                "pearson_r_bbox_area": float(r_area),
                "pearson_r_face_conf": float(r_conf),
                "pearson_r_frame_idx": float(r_pos),
            })
    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_csv(AUDIT_DIR / "frame_quality_and_position_audit.csv", index=False)

    # Plots
    # Plot 1: REAL vs DEEPFAKE video probability shift across 4 conditions
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5), sharey=True)
    cx = np.arange(len(VIDEO_CONDITIONS))
    for i, m in enumerate(MODELS):
        ax = axes[i]
        s = shift_df[shift_df["model"] == m].set_index("condition").loc[VIDEO_CONDITIONS]
        ax.plot(cx, s["real_mean_prob"], marker="o", color="#2b5c8f", label="REAL mean P(FAKE)", linewidth=2)
        ax.plot(cx, s["fake_mean_prob"], marker="s", color="#c44e52", label="DEEPFAKE mean P(FAKE)", linewidth=2)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.9)
        ax.set_xticks(cx)
        ax.set_xticklabels(["orig", "mp4v", "240p", "comb"], fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(m, fontsize=9, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Mean Video P(FAKE)")
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Video-Level REAL vs. DEEPFAKE Probability Shift Across 4 Video Conditions", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(AUDIT_DIR / "probability_shift_by_condition.png", dpi=180)
    plt.close(fig)

    # Plot 2: Mean vs Median aggregation + 469_481 FNR / 866_878 FPR (Frame vs Video)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].scatter(agg_df["prob_mean"], agg_df["prob_median"], c=agg_df["any_agg_flip_05"], cmap="coolwarm", alpha=0.75, s=28)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.9)
    axes[0].axvline(0.5, color="gray", linestyle=":", linewidth=0.8)
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    axes[0].set_xlabel("Mean Video Prob")
    axes[0].set_ylabel("Median Video Prob")
    axes[0].set_title(f"Mean vs. Median (Flips: {int(agg_df['any_agg_flip_05'].sum())}/{len(agg_df)})", fontsize=10, fontweight="bold")

    p4 = pair_df[(pair_df["pair_id"] == "469_481") & (pair_df["condition"] == "original")].set_index("model").loc[MODELS]
    mx = np.arange(len(MODELS))
    axes[1].bar(mx - 0.18, p4["frame_fnr_05"], width=0.36, label="Frame FNR", color="#e07b7e")
    axes[1].bar(mx + 0.18, p4["video_fnr_05"], width=0.36, label="Video FNR", color="#c44e52")
    axes[1].set_xticks(mx); axes[1].set_xticklabels(MODELS, rotation=24, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.08); axes[1].set_ylabel("FNR"); axes[1].set_title("469_481 Original: Frame vs. Video FNR", fontsize=10, fontweight="bold"); axes[1].legend(fontsize=8)

    p8 = pair_df[(pair_df["pair_id"] == "866_878") & (pair_df["condition"] == "original")].set_index("model").loc[MODELS]
    axes[2].bar(mx - 0.18, p8["frame_fpr_05"], width=0.36, label="Frame FPR", color="#759ec9")
    axes[2].bar(mx + 0.18, p8["video_fpr_05"], width=0.36, label="Video FPR", color="#2b5c8f")
    axes[2].set_xticks(mx); axes[2].set_xticklabels(MODELS, rotation=24, ha="right", fontsize=8)
    axes[2].set_ylim(0, 1.08); axes[2].set_ylabel("FPR"); axes[2].set_title("866_878 Original: Frame vs. Video FPR", fontsize=10, fontweight="bold"); axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(AUDIT_DIR / "aggregation_and_pair_audit.png", dpi=180)
    plt.close(fig)

    # Plot 3: Threshold instability across 5 folds
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m, col in zip(MODELS, ["#4c72b0", "#1b9e77", "#dd8452", "#7570b3", "#e7298a"]):
        st = thr_df[thr_df["model"] == m].sort_values("fold")
        ax.plot(st["fold"], st["thr_mean_youden_val"], marker="o", label=f"{m} (youden_val)", color=col)
    ax.axhline(0.50, color="black", linestyle="--", linewidth=1.0, label="fixed_0.50")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("LOPO Fold (4 Validation Videos / Fold)")
    ax.set_ylabel("Validation-Selected Threshold")
    ax.set_title("Validation Threshold Instability Across 5 Folds (N=4 Val Videos/Fold)", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(AUDIT_DIR / "threshold_instability_across_folds.png", dpi=180)
    plt.close(fig)

    # Integrity audit
    source_files = [
        VID_DIR / "video_level_predictions.csv",
        VID_DIR / "frame_extraction_and_video_audit.csv",
        VID_DIR / "features" / "video_original.npz",
        VID_DIR / "features" / "video_compressed_mp4v.npz",
        VID_DIR / "features" / "video_lowres_240p_mp4v.npz",
        VID_DIR / "features" / "video_combined_severe_video.npz",
    ]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frame_to_video_mean_max_abs_diff": max_repro_diff,
        "n_frame_rows": int(len(frames_df)),
        "n_video_rows": int(len(vid_preds)),
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p) for p in source_files},
    }
    with open(AUDIT_DIR / "integrity_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Markdown report
    n_flips = int(agg_df["any_agg_flip_05"].sum())
    lines = [
        "# Video Failure & Probability Calibration Audit Report",
        "",
        "> **Scope & Rules:** Diagnostic audit of `video_level_robustness_evaluation/` (`N = 20` videos, `640` frames/condition, `5` frozen models). Zero retraining, zero synthetic data, and zero test-label selection.",
        "",
        f"- **Frame-to-Video Mean Parity:** Recomputed 12,800 frame probabilities match `video_level_predictions.csv` `prob_mean` to `{max_repro_diff:.2e}` max abs diff.",
        f"- **Aggregation Flips (`tau = 0.50`):** Out of `{len(agg_df)}` `(model, condition, video)` tuples, `{n_flips}` changed classification between `mean`, `median`, and `trimmed_mean`.",
        "",
        "## 1. Cross-Condition Probability Shift (`mean` Video P(FAKE))",
        "| Model | Condition | REAL Mean P (FPR@0.5) | DEEPFAKE Mean P (FNR@0.5) | FAKE - REAL Gap |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in shift_df.iterrows():
        lines.append(
            f"| `{r['model']}` | `{r['condition']}` | {r['real_mean_prob']:.3f} ({r['real_fpr_05']:.1%}) | {r['fake_mean_prob']:.3f} ({r['fake_fnr_05']:.1%}) | {r['fake_minus_real_mean_gap']:+.3f} |"
        )

    lines += [
        "",
        "## 2. Pair Hotspots: `469_481` (FNR) & `866_878` (FPR) — Frame vs. Video (`fixed_0.50`)",
        "| Model | Condition | `469_481` Frame FNR -> Video FNR (FN Videos) | `866_878` Frame FPR -> Video FPR (FP Videos) |",
        "|---|---|---|---|",
    ]
    for m in MODELS:
        for cond in VIDEO_CONDITIONS:
            r4 = pair_df[(pair_df["model"] == m) & (pair_df["condition"] == cond) & (pair_df["pair_id"] == "469_481")].iloc[0]
            r8 = pair_df[(pair_df["model"] == m) & (pair_df["condition"] == cond) & (pair_df["pair_id"] == "866_878")].iloc[0]
            lines.append(
                f"| `{m}` | `{cond}` | {r4['frame_fnr_05']:.1%} -> {r4['video_fnr_05']:.1%} (`{r4['fn_videos'] or 'none'}`) | "
                f"{r8['frame_fpr_05']:.1%} -> {r8['video_fpr_05']:.1%} (`{r8['fp_videos'] or 'none'}`) |"
            )

    lines += [
        "",
        "## 3. Threshold Instability Across 5 Folds (`4` Validation Videos / Fold)",
        "| Model | `youden_val` Min–Max (SD) | `shrunk_val` Min–Max (SD) |",
        "|---|---:|---:|",
    ]
    for m in MODELS:
        st = thr_df[thr_df["model"] == m]
        lines.append(
            f"| `{m}` | {st['thr_mean_youden_val'].min():.3f}–{st['thr_mean_youden_val'].max():.3f} ({st['thr_mean_youden_val'].std(ddof=1):.3f}) | "
            f"{st['thr_mean_shrunk_val'].min():.3f}–{st['thr_mean_shrunk_val'].max():.3f} ({st['thr_mean_shrunk_val'].std(ddof=1):.3f}) |"
        )

    lines += [
        "",
        "## 4. Artifacts",
        "- [probability_shift_by_condition.png](file:///" + str(AUDIT_DIR / "probability_shift_by_condition.png").replace("\\", "/") + ")",
        "- [aggregation_and_pair_audit.png](file:///" + str(AUDIT_DIR / "aggregation_and_pair_audit.png").replace("\\", "/") + ")",
        "- [threshold_instability_across_folds.png](file:///" + str(AUDIT_DIR / "threshold_instability_across_folds.png").replace("\\", "/") + ")",
        "- [frame_level_probabilities.csv](file:///" + str(AUDIT_DIR / "frame_level_probabilities.csv").replace("\\", "/") + ")",
        "- [video_frame_distribution_stats.csv](file:///" + str(AUDIT_DIR / "video_frame_distribution_stats.csv").replace("\\", "/") + ")",
        "- [video_aggregation_comparison.csv](file:///" + str(AUDIT_DIR / "video_aggregation_comparison.csv").replace("\\", "/") + ")",
        "- [per_condition_probability_shift.csv](file:///" + str(AUDIT_DIR / "per_condition_probability_shift.csv").replace("\\", "/") + ")",
        "- [pair_error_audit.csv](file:///" + str(AUDIT_DIR / "pair_error_audit.csv").replace("\\", "/") + ")",
        "- [threshold_stability_audit.csv](file:///" + str(AUDIT_DIR / "threshold_stability_audit.csv").replace("\\", "/") + ")",
        "- [frame_quality_and_position_audit.csv](file:///" + str(AUDIT_DIR / "frame_quality_and_position_audit.csv").replace("\\", "/") + ")",
        "- [integrity_audit.json](file:///" + str(AUDIT_DIR / "integrity_audit.json").replace("\\", "/") + ")",
    ]
    (AUDIT_DIR / "video_failure_calibration_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Completed video_failure_calibration_audit successfully.")


if __name__ == "__main__":
    main()
