"""
=============================================================================
Phase 4: Multimodal Fusion Model Trainer
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Key Guarantees:
1. Validates strictly on val_split after every epoch.
2. Selects and saves the best model checkpoint exclusively using validation performance (lowest val_loss).
3. NEVER accesses, evaluates, or leaks test split data during training or model selection.
4. Early stopping prevents overfitting on small datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from fusion.dataset import FusionDataSplit
from fusion.model import MultimodalFusionClassifier


class FusionTrainer:
    """
    Trainer for MultimodalFusionClassifier with validation-driven checkpointing.

    Parameters
    ----------
    model : MultimodalFusionClassifier
    learning_rate : float
        Initial learning rate (default: 1e-3).
    weight_decay : float
        L2 regularization weight decay (default: 1e-4).
    batch_size : int
        Mini-batch size (default: 16).
    max_epochs : int
        Maximum training epochs (default: 50).
    patience : int
        Early stopping patience epochs on validation loss (default: 10).
    device : str
        Compute device ('cpu' or 'cuda').
    random_seed : int
        Reproducibility seed.
    """

    def __init__(
        self,
        model: MultimodalFusionClassifier,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 16,
        max_epochs: int = 50,
        patience: int = 10,
        device: str = "cpu",
        random_seed: int = 42,
    ) -> None:
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device
        self.random_seed = random_seed

        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

        self.model.to(self.device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )

    def train(
        self,
        train_split: FusionDataSplit,
        val_split: FusionDataSplit,
        checkpoints_dir: Path,
        verbose: bool = True,
    ) -> Dict:
        """
        Execute training loop with validation checkpoint selection.

        CRITICAL REQUIREMENT:
        The best checkpoint is chosen exclusively by validation performance.
        The test split is NOT accepted or referenced in this method.

        Parameters
        ----------
        train_split : FusionDataSplit
            Training data (96 samples from disjoint video pairs).
        val_split : FusionDataSplit
            Validation data (32 samples from held-out video pair).
        checkpoints_dir : Path
            Directory to save 'best_checkpoint.pt'.
        verbose : bool
            Whether to print progress per epoch.

        Returns
        -------
        dict
            Training summary containing history, best epoch, and best val metrics.
        """
        checkpoints_dir = Path(checkpoints_dir)
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = checkpoints_dir / "best_checkpoint.pt"

        # Prepare PyTorch datasets
        train_ds = TensorDataset(
            torch.from_numpy(train_split.X).float(),
            torch.from_numpy(train_split.y).float(),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        history: Dict[str, list] = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
            "val_roc_auc": [],
            "lr": [],
        }

        best_val_loss = float("inf")
        best_epoch = -1
        best_val_metrics: Dict[str, float] = {}
        epochs_without_improvement = 0

        if verbose:
            print("\n" + "=" * 76)
            print("MULTIMODAL FUSION CLASSIFIER TRAINING")
            print(f"  Architecture: MLP [Input: {self.model.in_features} -> {self.model.hidden_dims} -> 1]")
            print(f"  Train samples: {len(train_split)} ({train_split.class_counts})")
            print(f"  Val samples:   {len(val_split)} ({val_split.class_counts})")
            print(f"  Batch size: {self.batch_size} | Max epochs: {self.max_epochs} | Patience: {self.patience}")
            print(f"  Selection criterion: Validation Loss (min)")
            print("=" * 76)

        for epoch in range(1, self.max_epochs + 1):
            # --- 1. Train epoch ---
            self.model.train()
            running_loss = 0.0
            all_train_preds, all_train_targets = [], []

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x).squeeze(-1)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * len(batch_y)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                all_train_preds.extend(preds)
                all_train_targets.extend(batch_y.cpu().numpy().astype(int))

            epoch_train_loss = running_loss / len(train_split)
            epoch_train_acc = accuracy_score(all_train_targets, all_train_preds)

            # --- 2. Validation evaluation ---
            val_loss, val_acc, val_f1, val_roc_auc = self.evaluate_split(val_split)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step(val_loss)

            history["epoch"].append(epoch)
            history["train_loss"].append(float(epoch_train_loss))
            history["train_acc"].append(float(epoch_train_acc))
            history["val_loss"].append(float(val_loss))
            history["val_acc"].append(float(val_acc))
            history["val_f1"].append(float(val_f1))
            history["val_roc_auc"].append(float(val_roc_auc))
            history["lr"].append(float(current_lr))

            # --- 3. Best checkpoint selection ---
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_epoch = epoch
                best_val_metrics = {
                    "val_loss": float(val_loss),
                    "val_acc": float(val_acc),
                    "val_f1": float(val_f1),
                    "val_roc_auc": float(val_roc_auc),
                    "train_loss": float(epoch_train_loss),
                    "train_acc": float(epoch_train_acc),
                }
                epochs_without_improvement = 0

                # Save best checkpoint
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "in_features": self.model.in_features,
                        "hidden_dims": self.model.hidden_dims,
                        "dropout": self.model.dropout_rate,
                        "selection_criterion": "lowest_validation_loss",
                        "best_val_metrics": best_val_metrics,
                    },
                    best_checkpoint_path,
                )
                marker = " [* BEST CHECKPOINT SAVED]"
            else:
                epochs_without_improvement += 1
                marker = ""

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{self.max_epochs:02d} | "
                    f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.3f} | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f} AUC: {val_roc_auc:.3f}"
                    f"{marker}"
                )

            # --- 4. Early stopping check ---
            if epochs_without_improvement >= self.patience:
                if verbose:
                    print(
                        f"\n  [!] Early stopping triggered at epoch {epoch} "
                        f"(no validation loss improvement for {self.patience} epochs)."
                    )
                break

        if verbose:
            print("\n" + "-" * 76)
            print(f"TRAINING COMPLETE. Best Checkpoint: Epoch {best_epoch}")
            print(f"  Best Val Loss: {best_val_metrics.get('val_loss', 0.0):.4f}")
            print(f"  Best Val Acc:  {best_val_metrics.get('val_acc', 0.0)*100:.2f}%")
            print(f"  Best Val F1:   {best_val_metrics.get('val_f1', 0.0):.4f}")
            print(f"  Best Val AUC:  {best_val_metrics.get('val_roc_auc', 0.0):.4f}")
            print(f"  Saved to:      {best_checkpoint_path}")
            print("-" * 76)

        return {
            "best_checkpoint_path": str(best_checkpoint_path),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "history": history,
            "total_epochs_trained": len(history["epoch"]),
        }

    @torch.no_grad()
    def evaluate_split(self, split: FusionDataSplit) -> Tuple[float, float, float, float]:
        """
        Evaluate model on a given data split (used during training for val_split).

        Returns
        -------
        loss, accuracy, f1, roc_auc
        """
        self.model.eval()
        t_x = torch.from_numpy(split.X).float().to(self.device)
        t_y = torch.from_numpy(split.y).float().to(self.device)

        logits = self.model(t_x).squeeze(-1)
        loss = self.criterion(logits, t_y).item()

        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        targets = split.y

        acc = float(accuracy_score(targets, preds))
        f1 = float(f1_score(targets, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(targets, probs))
        except Exception:
            auc = 0.5

        return loss, acc, f1, auc
