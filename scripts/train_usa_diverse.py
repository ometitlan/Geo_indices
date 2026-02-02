"""
Entrenamiento DINOv2 + DeepSet - Dataset USA Diverso
=====================================================

Entrena con datos de 5 regiones de USA con pesos de clase
para manejar el desbalance (Suelo es clase muy rara).

Uso:
    python train_usa_diverse.py --epochs 50
    python train_usa_diverse.py --mode finetuned --epochs 100
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from models.dinov2_deepset import (
    DINOv2DeepSet,
    create_dinov2_deepset
)


# ============================================================
# Dataset para USA Diverse (NAIP: 4 canales, 0-255)
# ============================================================

class USADiverseDataset(Dataset):
    """Dataset para datos NAIP de USA (4 canales: R, G, B, NIR)."""

    def __init__(self, data_dir: str, split: str = "train"):
        self.data_dir = Path(data_dir)

        patches_file = self.data_dir / f"{split}_patches.npy"
        props_file = self.data_dir / f"{split}_proportions.npy"

        self.patches = np.load(patches_file)  # (N, 4, 32, 32)
        self.proportions = np.load(props_file)  # (N, 4)

        print(f"Loaded {len(self.patches)} samples for {split}")
        print(f"  Shape: {self.patches.shape}")

        # Estadísticas para normalización (NAIP: 0-255)
        self.mean = torch.tensor([128., 128., 128., 128.]).view(4, 1, 1)
        self.std = torch.tensor([64., 64., 64., 64.]).view(4, 1, 1)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx].astype(np.float32))
        props = torch.from_numpy(self.proportions[idx].astype(np.float32))

        # Normalizar NAIP (0-255 -> ~[-2, 2])
        patch = (patch - self.mean) / self.std

        # Expandir para formato bag (1, 4, 32, 32)
        patch = patch.unsqueeze(0)

        # Mask: solo 1 patch válido
        mask = torch.tensor([True], dtype=torch.bool)

        return patch, props, mask


def collate_fn(batch):
    patches, props, masks = zip(*batch)
    return torch.stack(patches), torch.stack(props), torch.stack(masks)


# ============================================================
# Loss con pesos de clase
# ============================================================

class WeightedHybridLoss(nn.Module):
    """Hybrid Loss con pesos de clase para datos desbalanceados."""

    def __init__(self, class_weights=None, alpha=0.3):
        super().__init__()
        self.alpha = alpha

        if class_weights is None:
            # Pesos por defecto basados en el dataset:
            # Vegetación: 10000, Suelo: 236, Agua: 4771, Urbano: 10000
            # Invertir frecuencia: más peso a clases raras
            class_weights = torch.tensor([1.0, 42.0, 2.1, 1.0])

        self.register_buffer('class_weights', class_weights)

    def forward(self, pred, target):
        # MSE ponderado por clase
        mse_per_class = (pred - target) ** 2  # (B, C)
        weighted_mse = (mse_per_class * self.class_weights).mean()

        # KL Divergence para distribución
        pred_log = torch.log(pred + 1e-8)
        kl = torch.sum(target * (torch.log(target + 1e-8) - pred_log), dim=-1).mean()

        return self.alpha * weighted_mse + (1 - self.alpha) * kl


# ============================================================
# Trainer
# ============================================================

class USADiverseTrainer:
    """Trainer para dataset USA Diverso."""

    def __init__(
        self,
        mode: str = "frozen",
        lr: float = 1e-3,
        device: str = "auto"
    ):
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = torch.device("cpu")
                print("Using CPU")
        else:
            self.device = torch.device(device)

        # Modelo con 4 canales (NAIP: R, G, B, NIR)
        print(f"\nCreating DINOv2-DeepSet model (mode: {mode}, 4 channels)...")
        self.model = create_dinov2_deepset(
            mode=mode,
            input_channels=4,  # NAIP: R, G, B, NIR
            num_classes=4,
            dinov2_model="dinov2_vitb14"
        )
        self.model = self.model.to(self.device)

        print(f"Total parameters: {self.model.get_total_params():,}")
        print(f"Trainable parameters: {self.model.get_trainable_params():,}")

        # Loss con pesos de clase
        # Suelo tiene 42x menos muestras que Vegetación/Urbano
        class_weights = torch.tensor([1.0, 42.0, 2.1, 1.0]).to(self.device)
        self.criterion = WeightedHybridLoss(class_weights=class_weights, alpha=0.3)

        # Optimizador
        if mode == "frozen":
            self.optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr,
                weight_decay=0.01
            )
        else:
            backbone_params = []
            head_params = []
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if 'phi' in name and 'channel_adapter' not in name:
                        backbone_params.append(param)
                    else:
                        head_params.append(param)

            self.optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': lr * 0.1},
                {'params': head_params, 'lr': lr}
            ], weight_decay=0.01)

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )

        self.best_val_r2 = -float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'val_r2': [], 'val_rmse': []}

        self.checkpoint_dir = Path(__file__).parent.parent / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0

        for batch_idx, (patches, props, masks) in enumerate(dataloader):
            patches = patches.to(self.device)
            props = props.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            preds = self.model(patches, masks)
            loss = self.criterion(preds, props)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")

        return total_loss / len(dataloader)

    @torch.no_grad()
    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for patches, props, masks in dataloader:
            patches = patches.to(self.device)
            props = props.to(self.device)
            masks = masks.to(self.device)

            preds = self.model(patches, masks)
            loss = self.criterion(preds, props)

            total_loss += loss.item()
            all_preds.append(preds.cpu())
            all_targets.append(props.cpu())

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)

        # Métricas
        rmse = torch.sqrt(((all_preds - all_targets) ** 2).mean()).item()

        ss_res = ((all_targets - all_preds) ** 2).sum()
        ss_tot = ((all_targets - all_targets.mean()) ** 2).sum()
        r2 = (1 - ss_res / (ss_tot + 1e-8)).item()

        # R² por clase
        class_names = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
        class_r2 = {}
        for c in range(4):
            ss_res_c = ((all_targets[:, c] - all_preds[:, c]) ** 2).sum()
            ss_tot_c = ((all_targets[:, c] - all_targets[:, c].mean()) ** 2).sum()
            class_r2[class_names[c]] = (1 - ss_res_c / (ss_tot_c + 1e-8)).item()

        return {
            'loss': total_loss / len(dataloader),
            'rmse': rmse,
            'r2': r2,
            'class_r2': class_r2
        }

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_r2': self.best_val_r2,
            'history': self.history
        }

        torch.save(checkpoint, self.checkpoint_dir / "dinov2_usa_last.pt")

        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "dinov2_usa_best.pt")
            print(f"  [BEST] Saved best model (R2: {self.best_val_r2:.4f})")

    def train(self, train_loader, val_loader, epochs=50, patience=15):
        print(f"\n{'=' * 60}")
        print(f"Starting training for {epochs} epochs")
        print(f"{'=' * 60}\n")

        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            print(f"Epoch {epoch}/{epochs}")

            train_loss = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            self.scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['val_rmse'].append(val_metrics['rmse'])

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val R²:     {val_metrics['r2']:.4f}")
            print(f"  Val RMSE:   {val_metrics['rmse']:.4f}")
            print(f"  Time:       {time.time() - t0:.1f}s")

            print("  Per-class R²:")
            for name, r2 in val_metrics['class_r2'].items():
                print(f"    {name}: {r2:.4f}")

            is_best = val_metrics['r2'] > self.best_val_r2
            if is_best:
                self.best_val_r2 = val_metrics['r2']
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            self.save_checkpoint(epoch, is_best)

            if epochs_no_improve >= patience:
                print(f"\nEarly stopping after {epoch} epochs")
                break

            print()

        print(f"\n{'=' * 60}")
        print(f"Training complete! Best R²: {self.best_val_r2:.4f}")
        print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='frozen', choices=['frozen', 'finetuned'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--patience', type=int, default=15)
    args = parser.parse_args()

    if args.lr is None:
        args.lr = 1e-3 if args.mode == 'frozen' else 1e-4

    # Datos
    data_dir = Path(__file__).parent.parent / "data" / "processed" / "usa_diverse" / "patches"

    print(f"\n{'=' * 60}")
    print("DINOv2 + DeepSet - USA Diverse Dataset")
    print(f"{'=' * 60}")
    print(f"\nConfiguration:")
    print(f"  Mode: {args.mode}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Data dir: {data_dir}")

    # Cargar datos
    print("\nLoading data...")
    train_dataset = USADiverseDataset(data_dir, split='train')
    val_dataset = USADiverseDataset(data_dir, split='val')

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )

    # Trainer
    trainer = USADiverseTrainer(mode=args.mode, lr=args.lr)

    # Entrenar
    trainer.train(train_loader, val_loader, epochs=args.epochs, patience=args.patience)


if __name__ == "__main__":
    main()
