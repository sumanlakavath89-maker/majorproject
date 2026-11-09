"""
=============================================================================
Ablation Study: Model Training & Validation Checkpointing
Project: Deepfake Detection Using Fourier Transform and Vision Transformer
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Key Guarantees:
1. Validates strictly on val_split after every epoch.
2. Selects best checkpoint based exclusively on minimum validation loss (val_loss).
3. NEVER accesses or evaluates test split data during training or model selection.
4. Early stopping with patience=10 prevents overfitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from ablation_study.dataset import AblationSplitData
from ablation_study.models import AblationClassifier


class AblationTrainer:
    """
    Dedicated trainer for ablation experiments with validation-driven checkpointing.
    """

    def __init__(
        self,
        model: AblationClassifier,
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
        train_split: AblationSplitData,
        val_split: AblationSplitData,
        checkpoint_save_path: Path,
        verbose: bool = True,
    ) -> Dict:
        """
        Execute training loop and save best checkpoint on minimum val_loss.
        """
        train_loader = train_split.to_dataloader(batch_size=self.batch_size, shuffle=True)
        val_loader = val_split.to_dataloader(batch_size=self.batch_size, shuffle=False)

        checkpoint_save_path = Path(checkpoint_save_path)
        checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)

        history = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
            "val_roc_auc": [],
        }

        best_val_loss = float("inf")
        best_epoch = 0
        best_state = None
        best_metrics = {}
        epochs_no_improve = 0

        if verbose:
            print(f"\nTraining {self.model.in_features}-d classifier ({self.max_epochs} max epochs, patience={self.patience})...")

        for epoch in range(1, self.max_epochs + 1):
            # Training epoch
            self.model.train()
            train_losses = []
            train_preds = []
            train_targets = []

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimizer.step()

                train_losses.append(loss.item())
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                train_preds.extend((probs >= 0.5).astype(int).flatten().tolist())
                train_targets.extend(batch_y.cpu().numpy().flatten().tolist())

            epoch_train_loss = float(np.mean(train_losses))
            epoch_train_acc = float(accuracy_score(train_targets, train_preds))

            # Validation epoch
            self.model.eval()
            val_losses = []
            val_probs = []
            val_targets = []

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    logits = self.model(batch_x)
                    loss = self.criterion(logits, batch_y)
                    val_losses.append(loss.item())

                    probs = torch.sigmoid(logits).cpu().numpy().flatten()
                    val_probs.extend(probs.tolist())
                    val_targets.extend(batch_y.cpu().numpy().flatten().tolist())

            epoch_val_loss = float(np.mean(val_losses))
            self.scheduler.step(epoch_val_loss)

            val_targets_arr = np.array(val_targets, dtype=int)
            val_probs_arr = np.array(val_probs, dtype=float)
            val_preds_arr = (val_probs_arr >= 0.5).astype(int)

            epoch_val_acc = float(accuracy_score(val_targets_arr, val_preds_arr))
            epoch_val_f1 = float(f1_score(val_targets_arr, val_preds_arr, zero_division=0))
            try:
                epoch_val_auc = float(roc_auc_score(val_targets_arr, val_probs_arr))
            except Exception:
                epoch_val_auc = 0.50

            history["epoch"].append(epoch)
            history["train_loss"].append(epoch_train_loss)
            history["train_acc"].append(epoch_train_acc)
            history["val_loss"].append(epoch_val_loss)
            history["val_acc"].append(epoch_val_acc)
            history["val_f1"].append(epoch_val_f1)
            history["val_roc_auc"].append(epoch_val_auc)

            # Checkpoint selection: lowest val_loss
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                best_metrics = {
                    "best_epoch": best_epoch,
                    "val_loss": best_val_loss,
                    "val_acc": epoch_val_acc,
                    "val_f1": epoch_val_f1,
                    "val_roc_auc": epoch_val_auc,
                    "train_loss": epoch_train_loss,
                    "train_acc": epoch_train_acc,
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if verbose and (epoch % 5 == 0 or epoch == 1 or epochs_no_improve == 0):
                mark = " *" if epochs_no_improve == 0 else ""
                print(f"  Epoch {epoch:02d}/{self.max_epochs} | "
                      f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | "
                      f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}, AUC: {epoch_val_auc:.4f}{mark}")

            if epochs_no_improve >= self.patience:
                if verbose:
                    print(f"  Early stopping triggered at epoch {epoch} (no improvement in {self.patience} epochs).")
                break

        # Save best model checkpoint
        torch.save(
            {
                "model_state_dict": best_state,
                "epoch": best_epoch,
                "in_features": self.model.in_features,
                "hidden_dims": self.model.hidden_dims,
                "dropout": self.model.dropout_rate,
                "best_val_metrics": best_metrics,
                "selection_criterion": "lowest_validation_loss",
            },
            checkpoint_save_path,
        )

        # Restore best weights to model
        self.model.load_state_dict(best_state)
        self.model.eval()

        if verbose:
            print(f"  [OK] Saved best checkpoint (Epoch {best_epoch}, Val Loss: {best_val_loss:.4f}) to: {checkpoint_save_path.name}")

        return {
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "history": history,
            "checkpoint_path": str(checkpoint_save_path),
        }

