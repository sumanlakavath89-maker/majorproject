"""
=============================================================================
Phase 5: Core Deepfake Predictor & Multimodal Feature Pipeline
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Responsibilities:
1. Load and verify compatibility of the best Phase 4 model checkpoint.
2. Load the training-only fitted StandardScaler without statistical leakage.
3. Preprocess facial crops (224x224 RGB, Lanczos resampling).
4. Extract 158-dimensional Fourier Radial Power Spectrum features.
5. Extract 768-dimensional Vision Transformer (ViT-Base/16) [CLS] token embedding.
6. Concatenate into the standardized 926-dimensional multimodal feature vector.
7. Scale features using the training scaler and compute forensic predictions.
8. Enforce scientific disclaimers: scores are uncalibrated prototype model activations.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.preprocessing import StandardScaler

from fourier.fft_analysis import compute_2d_fft, load_image_as_grayscale
from fourier.radial_spectrum import compute_radial_power_spectrum
from fusion.dataset import FFT_BINS, TOTAL_FEATURE_DIM, VIT_EMBEDDING_DIM
from fusion.model import MultimodalFusionClassifier
from vit.vit_extractor import ViTFeatureExtractor

RESEARCH_PROTOTYPE_DISCLAIMER: str = (
    "RESEARCH PROTOTYPE NOTICE: This deepfake detector is an academic research prototype "
    "trained on 20 FaceForensics++ c23 source sequences. The output score represents raw "
    "uncalibrated sigmoid activation and is NOT a calibrated Bayesian probability. "
    "Predictions should be interpreted as diagnostic indicators, not forensic certainty."
)

EXPERIMENTAL_MILD_DISCLAIMER: str = (
    "EXPERIMENTAL PROVISIONAL MODEL NOTICE: mild_70_30 (5-Fold LOPO Ensemble) is an "
    "uncalibrated research-prototype ensemble evaluated on 5 FaceForensics++ c23 pairs "
    "(Deepfakes only). It is NOT production-ready or calibrated; heavy blur/low-res "
    "inputs may elevate false positives."
)


class BalancedLayerNormFusionMLP(nn.Module):
    """LayerNorm-MLP (128 -> 32 -> 1) matching clean_degradation_balanced_evaluation."""

    def __init__(
        self,
        in_features: int = 926,
        hidden_dims: Tuple[int, int] = (128, 32),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(p=max(0.2, dropout * 0.7)),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)


def normalize_sample_modalities(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact per-sample modality normalization from run_improved_lopo.py:
      - FFT (158-d): zero-mean, unit-std per image (+1e-6)
      - ViT (768-d): unit L2 norm per image (+1e-6)
    """
    X_fft = X[:, :FFT_BINS].copy()
    X_vit = X[:, FFT_BINS:].copy()

    fft_mean = X_fft.mean(axis=1, keepdims=True)
    fft_std = X_fft.std(axis=1, keepdims=True) + 1e-6
    X_fft_norm = (X_fft - fft_mean) / fft_std

    vit_l2 = np.linalg.norm(X_vit, axis=1, keepdims=True) + 1e-6
    X_vit_norm = X_vit / vit_l2

    return X_fft_norm.astype(np.float32), X_vit_norm.astype(np.float32)


class DeepfakePredictor:
    """
    Inference engine combining Fourier Transform and Vision Transformer.

    Parameters
    ----------
    checkpoint_path : Path or str
        Path to Phase 4 best model checkpoint (best_checkpoint.pt).
    scaler_path : Path or str, optional
        Path to saved training-only StandardScaler (scaler.pkl).
    device : str
        Compute device ('cpu' or 'cuda').
    threshold : float
        Decision boundary threshold (default: 0.50).
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[Path, str]] = None,
        scaler_path: Optional[Union[Path, str]] = None,
        device: str = "cpu",
        threshold: float = 0.50,
        model_mode: str = "legacy",
        ensemble_dir: Optional[Union[Path, str]] = None,
    ) -> None:
        if model_mode not in {"legacy", "mild_70_30"}:
            raise ValueError(f"Unsupported model_mode '{model_mode}'. Expected 'legacy' or 'mild_70_30'.")

        self.model_mode = model_mode
        self.device = device
        self.threshold = threshold
        self.ensemble_models: List[Tuple[BalancedLayerNormFusionMLP, StandardScaler, StandardScaler]] = []

        if self.model_mode == "legacy":
            if checkpoint_path is None:
                checkpoint_path = Path(__file__).resolve().parent.parent / "outputs" / "fusion" / "checkpoints" / "best_checkpoint.pt"
            self.checkpoint_path = Path(checkpoint_path)
            self.model, self.checkpoint_meta = self._load_and_verify_checkpoint(self.checkpoint_path)
            self.scaler_path = Path(scaler_path) if scaler_path else self._find_default_scaler()
            self.scaler = self._load_scaler(self.scaler_path)
        else:
            self.scaler_path = None
            self.scaler = None
            if checkpoint_path is not None:
                self.checkpoint_path = Path(checkpoint_path)
                sc_p = Path(scaler_path) if scaler_path else (self.checkpoint_path.parent / "scalers.pkl")
                model, meta, sc_fft, sc_vit = self._load_mild_fold(self.checkpoint_path, sc_p)
                self.ensemble_models.append((model, sc_fft, sc_vit))
                self.model = model
                self.checkpoint_meta = {**meta, "model_mode": "mild_70_30", "n_ensemble_folds": 1}
            else:
                base_dir = (
                    Path(ensemble_dir)
                    if ensemble_dir
                    else Path(__file__).resolve().parent.parent
                    / "clean_degradation_balanced_evaluation"
                    / "folds"
                    / "mild_70_30"
                )
                self.checkpoint_path = base_dir
                for fold in range(1, 6):
                    ck_p = base_dir / f"fold_{fold}" / "checkpoints" / "model.pt"
                    sc_p = base_dir / f"fold_{fold}" / "checkpoints" / "scalers.pkl"
                    model, _, sc_fft, sc_vit = self._load_mild_fold(ck_p, sc_p)
                    self.ensemble_models.append((model, sc_fft, sc_vit))
                self.model = self.ensemble_models[0][0]
                self.checkpoint_meta = {
                    "model_mode": "mild_70_30",
                    "n_ensemble_folds": len(self.ensemble_models),
                    "in_features": TOTAL_FEATURE_DIM,
                    "hidden_dims": (128, 32),
                    "ensemble_dir": str(base_dir),
                }

        # 3. Initialize Vision Transformer feature extractor
        self.vit_extractor = ViTFeatureExtractor(device=self.device, pretrained=True)

    def _load_mild_fold(
        self, checkpoint_path: Path, scaler_path: Path
    ) -> Tuple[BalancedLayerNormFusionMLP, Dict, StandardScaler, StandardScaler]:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"mild_70_30 checkpoint not found: {checkpoint_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"mild_70_30 scalers.pkl not found: {scaler_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        in_features = ckpt.get("in_features", TOTAL_FEATURE_DIM)
        if in_features != TOTAL_FEATURE_DIM:
            raise ValueError(f"Checkpoint feature dimension mismatch: {in_features} != {TOTAL_FEATURE_DIM}")
        hidden_dims = tuple(ckpt.get("hidden_dims", (128, 32)))
        model = BalancedLayerNormFusionMLP(in_features=in_features, hidden_dims=hidden_dims, dropout=0.5)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()

        with open(scaler_path, "rb") as f:
            sc_dict = pickle.load(f)
        if not isinstance(sc_dict, dict) or "sc_fft" not in sc_dict or "sc_vit" not in sc_dict:
            raise ValueError(f"Invalid scalers.pkl format at {scaler_path}: expected keys 'sc_fft', 'sc_vit'")
        sc_fft: StandardScaler = sc_dict["sc_fft"]
        sc_vit: StandardScaler = sc_dict["sc_vit"]
        if sc_fft.mean_.shape != (FFT_BINS,) or sc_vit.mean_.shape != (VIT_EMBEDDING_DIM,):
            raise ValueError(f"Scaler shape mismatch in {scaler_path}")

        meta = {
            "epoch": ckpt.get("epoch", "unknown"),
            "best_val_bal_loss": ckpt.get("best_val_bal_loss"),
            "in_features": in_features,
            "hidden_dims": hidden_dims,
        }
        return model, meta, sc_fft, sc_vit

    def _load_and_verify_checkpoint(
        self, checkpoint_path: Path
    ) -> Tuple[MultimodalFusionClassifier, Dict]:
        """
        Verify checkpoint existence, integrity, and architectural compatibility.

        Raises
        ------
        FileNotFoundError
            If checkpoint file does not exist.
        ValueError
            If checkpoint architecture or feature dimension is incompatible.
        """
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at: {checkpoint_path}. "
                "Ensure Phase 4 training was run (python main.py --train-fusion)."
            )

        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
        except Exception as err:
            raise RuntimeError(f"Failed to read checkpoint file {checkpoint_path}: {err}") from err

        in_features = ckpt.get("in_features", TOTAL_FEATURE_DIM)
        if in_features != TOTAL_FEATURE_DIM:
            raise ValueError(
                f"Checkpoint feature dimension mismatch: got {in_features}, expected {TOTAL_FEATURE_DIM}."
            )

        hidden_dims = tuple(ckpt.get("hidden_dims", (256, 64)))
        dropout = ckpt.get("dropout", 0.3)

        model = MultimodalFusionClassifier(
            in_features=in_features,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        state_dict = ckpt.get("model_state_dict", ckpt)
        try:
            model.load_state_dict(state_dict)
        except Exception as err:
            raise ValueError(
                f"Checkpoint state dict incompatible with MultimodalFusionClassifier: {err}"
            ) from err

        model.to(self.device)
        model.eval()

        meta = {
            "epoch": ckpt.get("epoch", "unknown"),
            "selection_criterion": ckpt.get("selection_criterion", "validation_loss"),
            "best_val_metrics": ckpt.get("best_val_metrics", {}),
            "in_features": in_features,
            "hidden_dims": hidden_dims,
        }

        return model, meta

    def _find_default_scaler(self) -> Path:
        """Locate default scaler path in outputs/fusion/."""
        candidate_paths = [
            self.checkpoint_path.parent / "scaler.pkl",
            self.checkpoint_path.parent.parent / "scaler.pkl",
            self.checkpoint_path.parent.parent / "checkpoints" / "scaler.pkl",
        ]
        for p in candidate_paths:
            if p.exists():
                return p
        # Default fallback path
        return self.checkpoint_path.parent.parent / "scaler.pkl"

    def _load_scaler(self, scaler_path: Path) -> StandardScaler:
        """
        Load training-only StandardScaler and verify shape compatibility.
        """
        if not scaler_path.exists():
            # If not yet saved as pickle, derive strictly from fusion_feature_matrix.npz
            npz_path = scaler_path.parent / "fusion_feature_matrix.npz"
            if npz_path.exists():
                with np.load(npz_path) as data:
                    X_train = data["X"][data["splits"] == "train"]
                scaler = StandardScaler().fit(X_train)
                scaler_path.parent.mkdir(parents=True, exist_ok=True)
                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)
                return scaler
            raise FileNotFoundError(
                f"StandardScaler not found at {scaler_path} and matrix archive missing."
            )

        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

        if not hasattr(scaler, "mean_") or scaler.mean_.shape != (TOTAL_FEATURE_DIM,):
            raise ValueError(
                f"Loaded scaler mean shape {getattr(scaler, 'mean_', None)} does not match ({TOTAL_FEATURE_DIM},)."
            )

        return scaler

    def extract_features(
        self,
        face_img: Union[Image.Image, np.ndarray, Path],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract the 926-d feature vector: 158-d FFT RPS + 768-d ViT CLS token.

        Parameters
        ----------
        face_img : PIL Image, numpy array (RGB), or Path
            Preprocessed 224x224 facial image.

        Returns
        -------
        fused : np.ndarray, shape (926,)
        fft_vec : np.ndarray, shape (158,)
        vit_cls : np.ndarray, shape (768,)
        """
        # Ensure PIL Image in RGB format
        if isinstance(face_img, (str, Path)):
            pil_img = Image.open(face_img).convert("RGB")
        elif isinstance(face_img, np.ndarray):
            pil_img = Image.fromarray(face_img).convert("RGB")
        elif isinstance(face_img, Image.Image):
            pil_img = face_img.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(face_img)}")

        if pil_img.size != (224, 224):
            pil_img = pil_img.resize((224, 224), Image.Resampling.LANCZOS)

        # 1. Frequency feature extraction (158-d FFT Radial Power Spectrum)
        gray = pil_img.convert("L")
        gray_arr = np.asarray(gray, dtype=np.float64) / 255.0
        fft_shifted = compute_2d_fft(gray_arr)
        rps = compute_radial_power_spectrum(fft_shifted, num_bins=FFT_BINS)

        if rps.error or rps.log_power is None or len(rps.log_power) != FFT_BINS:
            raise RuntimeError(f"Fourier feature extraction failed: {rps.error}")

        fft_vec = rps.log_power.astype(np.float32)

        # 2. Spatial feature extraction (768-d ViT CLS embedding)
        tensor = self.vit_extractor.preprocess_image(pil_img)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        cls_tensor, _ = self.vit_extractor.extract_from_tensor(tensor)
        vit_cls = cls_tensor.squeeze(0).cpu().numpy().astype(np.float32)

        # 3. Concatenation in exact Phase 4 order: [FFT (158) || ViT (768)] = 926
        fused = np.concatenate([fft_vec, vit_cls], axis=-1).astype(np.float32)
        if fused.shape != (TOTAL_FEATURE_DIM,):
            raise ValueError(f"Extracted feature shape {fused.shape} != ({TOTAL_FEATURE_DIM},)")

        return fused, fft_vec, vit_cls

    def predict_face_crop(
        self,
        face_img: Union[Image.Image, np.ndarray, Path],
    ) -> Dict:
        """
        Run deepfake detection on a single 224x224 face crop.

        Returns
        -------
        dict
            Prediction verdict, uncalibrated score, raw logit, and diagnostic info.
        """
        fused_vec, fft_vec, vit_cls = self.extract_features(face_img)

        if self.model_mode == "legacy":
            scaled_vec = self.scaler.transform(fused_vec.reshape(1, -1)).astype(np.float32)
            tensor_x = torch.from_numpy(scaled_vec).float().to(self.device)
            with torch.no_grad():
                logit = float(self.model(tensor_x).squeeze().item())
                score = float(torch.sigmoid(torch.tensor(logit)).item())
            disclaimer = RESEARCH_PROTOTYPE_DISCLAIMER
            n_folds = 1
        else:
            fft_norm, vit_norm = normalize_sample_modalities(fused_vec.reshape(1, -1))
            fold_probs: List[float] = []
            fold_logits: List[float] = []
            with torch.no_grad():
                for fold_model, sc_fft, sc_vit in self.ensemble_models:
                    x_f = sc_fft.transform(fft_norm) / np.sqrt(float(FFT_BINS))
                    x_v = sc_vit.transform(vit_norm) / np.sqrt(float(VIT_EMBEDDING_DIM))
                    x_scaled = np.concatenate([x_f, x_v], axis=1).astype(np.float32)
                    tx = torch.from_numpy(x_scaled).float().to(self.device)
                    lg = float(fold_model(tx).squeeze().item())
                    fold_logits.append(lg)
                    fold_probs.append(float(torch.sigmoid(torch.tensor(lg)).item()))
            score = float(np.mean(fold_probs))
            logit = float(np.mean(fold_logits))
            disclaimer = EXPERIMENTAL_MILD_DISCLAIMER
            n_folds = len(self.ensemble_models)

        prediction = "DEEPFAKE" if score >= self.threshold else "REAL"

        return {
            "status": "SUCCESS",
            "prediction": prediction,
            "score": score,
            "raw_logit": float(logit),
            "threshold": float(self.threshold),
            "is_calibrated": False,
            "model_mode": self.model_mode,
            "n_ensemble_folds": n_folds,
            "feature_dim": TOTAL_FEATURE_DIM,
            "feature_breakdown": {
                "fft_rps_bins": FFT_BINS,
                "vit_cls_dims": VIT_EMBEDDING_DIM,
            },
            "fft_energy_mean": float(np.mean(fft_vec)),
            "vit_norm": float(np.linalg.norm(vit_cls)),
            "disclaimer": disclaimer,
        }
