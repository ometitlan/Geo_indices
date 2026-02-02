"""
Entrenamiento DINOv2 + DeepSet - Sistema HACK
==============================================

Entrena el modelo DINOv2-DeepSet para unmixing espectral.

Modos:
    --mode frozen    : DINOv2 congelado, solo entrena MLP (rápido, ~0.90 R²)
    --mode finetuned : Todo el modelo entrenable (mejor, ~0.92 R²)

Uso:
    python train_dinov2.py --mode frozen --epochs 50
    python train_dinov2.py --mode finetuned --epochs 100 --lr 1e-5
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
from torch.utils.data import DataLoader
import numpy as np

# Agregar directorio padre al path
sys.path.append(str(Path(__file__).parent.parent))

from models.dinov2_deepset import (
    DINOv2DeepSet,
    create_dinov2_deepset,
    HybridLoss
)
from utils.dataset import SpectralUnmixingDataset, BagCollator


class DINOv2Trainer:
    """Trainer para DINOv2-DeepSet."""

    def __init__(
        self,
        mode: str = "frozen",
        dinov2_model: str = "dinov2_vitb14",
        input_channels: int = 6,
        num_classes: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        device: str = "auto"
    ):
        # Configurar dispositivo
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
                print("Using Apple Silicon GPU")
            else:
                self.device = torch.device("cpu")
                print("Using CPU")
        else:
            self.device = torch.device(device)

        # Crear modelo
        print(f"\nCreating DINOv2-DeepSet model (mode: {mode})...")
        self.model = create_dinov2_deepset(
            mode=mode,
            input_channels=input_channels,
            num_classes=num_classes,
            dinov2_model=dinov2_model
        )
        self.model = self.model.to(self.device)

        print(f"Total parameters: {self.model.get_total_params():,}")
        print(f"Trainable parameters: {self.model.get_trainable_params():,}")

        # Pérdida
        self.criterion = HybridLoss(alpha=0.3)

        # Optimizador - diferentes LR para frozen vs finetuned
        if mode == "frozen":
            # Solo parámetros entrenables (MLP)
            self.optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            # Diferentes LR para backbone y head
            backbone_params = []
            head_params = []

            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if 'phi' in name and 'channel_adapter' not in name:
                        backbone_params.append(param)
                    else:
                        head_params.append(param)

            self.optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': lr * 0.1},  # Backbone: LR más bajo
                {'params': head_params, 'lr': lr}             # Head: LR normal
            ], weight_decay=weight_decay)

        # Scheduler
        self.scheduler = None

        # Métricas
        self.best_val_loss = float('inf')
        self.best_val_r2 = -float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_r2': [],
            'val_rmse': [],
            'learning_rate': []
        }

        # Directorios
        self.checkpoint_dir = Path("checkpoints")
        self.log_dir = Path("logs")
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Entrena una época."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, (patches, proportions, masks) in enumerate(dataloader):
            patches = patches.to(self.device)
            proportions = proportions.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            predictions = self.model(patches, masks)
            loss = self.criterion(predictions, proportions)

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")

        return total_loss / num_batches

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> dict:
        """Valida el modelo."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for patches, proportions, masks in dataloader:
            patches = patches.to(self.device)
            proportions = proportions.to(self.device)
            masks = masks.to(self.device)

            predictions = self.model(patches, masks)
            loss = self.criterion(predictions, proportions)

            total_loss += loss.item()
            all_preds.append(predictions.cpu())
            all_targets.append(proportions.cpu())

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        # Métricas
        rmse = torch.sqrt(((all_preds - all_targets) ** 2).mean()).item()

        # R² global
        ss_res = ((all_targets - all_preds) ** 2).sum()
        ss_tot = ((all_targets - all_targets.mean()) ** 2).sum()
        r2 = (1 - ss_res / (ss_tot + 1e-8)).item()

        # R² por clase
        class_r2 = {}
        class_names = ['Vegetacion', 'Suelo', 'Agua', 'Urbano']
        for c in range(all_preds.shape[1]):
            ss_res_c = ((all_targets[:, c] - all_preds[:, c]) ** 2).sum()
            ss_tot_c = ((all_targets[:, c] - all_targets[:, c].mean()) ** 2).sum()
            class_r2[class_names[c]] = (1 - ss_res_c / (ss_tot_c + 1e-8)).item()

        return {
            'loss': total_loss / len(dataloader),
            'rmse': rmse,
            'r2': r2,
            'class_r2': class_r2
        }

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Guarda checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_r2': self.best_val_r2,
            'history': self.history
        }

        # Guardar último
        path = self.checkpoint_dir / "dinov2_last.pt"
        torch.save(checkpoint, path)

        # Guardar mejor
        if is_best:
            best_path = self.checkpoint_dir / "dinov2_best.pt"
            torch.save(checkpoint, best_path)
            print(f"  Saved best model (R²: {self.best_val_r2:.4f})")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        patience: int = 15
    ):
        """Loop principal de entrenamiento."""
        print(f"\n{'=' * 60}")
        print(f"Starting training for {epochs} epochs")
        print(f"{'=' * 60}\n")

        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            print(f"Epoch {epoch}/{epochs}")

            # Entrenar
            train_loss = self.train_epoch(train_loader)

            # Validar
            val_metrics = self.validate(val_loader)

            # Actualizar scheduler
            if self.scheduler:
                self.scheduler.step()

            # Guardar historial
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['val_rmse'].append(val_metrics['rmse'])
            self.history['learning_rate'].append(current_lr)

            # Logging
            epoch_time = time.time() - epoch_start
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val R²:     {val_metrics['r2']:.4f}")
            print(f"  Val RMSE:   {val_metrics['rmse']:.4f}")
            print(f"  LR:         {current_lr:.2e}")
            print(f"  Time:       {epoch_time:.1f}s")

            # R² por clase
            print("  Per-class R²:")
            for name, r2 in val_metrics['class_r2'].items():
                print(f"    {name}: {r2:.4f}")

            # Check best model
            is_best = val_metrics['r2'] > self.best_val_r2
            if is_best:
                self.best_val_r2 = val_metrics['r2']
                self.best_val_loss = val_metrics['loss']
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # Guardar checkpoint
            self.save_checkpoint(epoch, is_best)

            # Early stopping
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping after {epoch} epochs")
                break

            print()

        # Guardar historial
        history_path = self.log_dir / f"history_dinov2_{self.run_id}.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        print(f"\n{'=' * 60}")
        print(f"Training complete!")
        print(f"Best validation R²: {self.best_val_r2:.4f}")
        print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="Train DINOv2-DeepSet model")
    parser.add_argument('--mode', type=str, default='frozen',
                        choices=['frozen', 'finetuned'],
                        help='Training mode: frozen (fast) or finetuned (better)')
    parser.add_argument('--dinov2-model', type=str, default='dinov2_vitb14',
                        choices=['dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14'],
                        help='DINOv2 model variant')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (default: 1e-3 for frozen, 1e-4 for finetuned)')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                        help='Path to processed data')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, cpu, mps')
    args = parser.parse_args()

    # Learning rate por defecto según modo
    if args.lr is None:
        args.lr = 1e-3 if args.mode == 'frozen' else 1e-4

    # Directorio de datos
    project_root = Path(r"C:\Users\Leonardo\OneDrive\Desktop\ProyectoHackunmixig\hack_spectral_unmixing\hack_spectral_unmixing")
    data_dir = project_root / args.data_dir

    print(f"\n{'=' * 60}")
    print("DINOv2 + DeepSet Training - HACK Spectral Unmixing")
    print(f"{'=' * 60}")
    print(f"\nConfiguration:")
    print(f"  Mode: {args.mode}")
    print(f"  DINOv2 model: {args.dinov2_model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Data dir: {data_dir}")

    # Crear trainer
    trainer = DINOv2Trainer(
        mode=args.mode,
        dinov2_model=args.dinov2_model,
        input_channels=6,
        num_classes=4,
        lr=args.lr,
        device=args.device
    )

    # Cargar datos
    print(f"\nLoading data from {data_dir}...")

    train_dataset = SpectralUnmixingDataset(
        data_dir=str(data_dir),
        split='train',
        max_instances=1,  # Un patch por bag para DINOv2
        normalize=True
    )

    val_dataset = SpectralUnmixingDataset(
        data_dir=str(data_dir),
        split='val',
        max_instances=1,
        normalize=True
    )

    collator = BagCollator(max_instances=1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,  # DINOv2 puede tener problemas con multiprocessing
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True
    )

    # Entrenar
    trainer.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        patience=args.patience
    )


if __name__ == "__main__":
    main()
