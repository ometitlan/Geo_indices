# Entrenar DINOv2+DeepSet con dataset v3 (16 regiones, 108K parches)
# GPU: RTX 3050 4GB VRAM - DINOv2 frozen, batch_size=16, mixed precision

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.dinov2_deepset import DINOv2DeepSet, HybridLoss

# ============================================================================
# Configuracion
# ============================================================================

CONFIG = {
    # Datos
    'data_dir': r'E:\Nuevos datos procesados',
    'checkpoint_dir': r'E:\nuevoscheckpoints',
    'checkpoint_name': 'dinov2_v3_best.pt',

    # Modelo (debe coincidir con checkpoint existente)
    'dinov2_model': 'dinov2_vitb14',
    'freeze_backbone': True,
    'input_channels': 4,
    'feature_dim': 768,
    'hidden_dims': [384, 192],
    'num_classes': 4,
    'aggregation': 'mean',
    'dropout': 0.3,

    # Entrenamiento - optimizado para RTX 3050 4GB
    'batch_size': 16,
    'epochs': 50,
    'lr': 5e-4,
    'weight_decay': 1e-4,
    'patience': 10,           # Early stopping
    'lr_patience': 5,         # ReduceLROnPlateau
    'lr_factor': 0.5,
    'grad_clip': 1.0,
    'use_amp': True,          # Mixed precision (ahorra VRAM)
    'num_workers': 2,

    # Loss
    'loss_alpha': 0.3,        # HybridLoss: alpha*KL + (1-alpha)*RMSE

    # Checkpoint anterior (para transfer learning)
    'pretrained_checkpoint': 'checkpoints/dinov2_usa_best.pt',

    # Clases
    'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
}


# ============================================================================
# Dataset
# ============================================================================

class PatchDataset(Dataset):
    """Dataset de parches individuales (1 parche = 1 bag de 1 instancia)."""

    def __init__(self, patches_path, proportions_path):
        self.patches = np.load(patches_path, mmap_mode='r')
        self.proportions = np.load(proportions_path)
        print(f"  Loaded {len(self.patches)} samples, shape={self.patches.shape}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx].copy()).float()   # (4, 32, 32)
        props = torch.from_numpy(self.proportions[idx].copy()).float()  # (4,)

        # Formato bag: (1, 4, 32, 32) con mask (1,)
        patch = patch.unsqueeze(0)  # (1, 4, 32, 32)
        mask = torch.ones(1, dtype=torch.bool)

        return patch, props, mask


# ============================================================================
# Entrenamiento
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss = 0
    n_batches = 0

    for patches, targets, masks in loader:
        patches = patches.to(device)
        targets = targets.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        if use_amp:
            with autocast():
                preds = model(patches, masks)
                loss = criterion(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(patches, masks)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def validate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0
    n_batches = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for patches, targets, masks in loader:
            patches = patches.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            if use_amp:
                with autocast():
                    preds = model(patches, masks)
                    loss = criterion(preds, targets)
            else:
                preds = model(patches, masks)
                loss = criterion(preds, targets)

            total_loss += loss.item()
            n_batches += 1
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)

    # R2
    ss_res = ((all_preds - all_targets) ** 2).sum()
    ss_tot = ((all_targets - all_targets.mean(axis=0)) ** 2).sum()
    r2 = 1 - ss_res / (ss_tot + 1e-8)

    # RMSE
    rmse = np.sqrt(((all_preds - all_targets) ** 2).mean())

    # MAE
    mae = np.abs(all_preds - all_targets).mean()

    return total_loss / n_batches, r2, rmse, mae, all_preds, all_targets


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("  ENTRENAR DINOv2+DeepSet v3 - 16 REGIONES")
    print("  GPU: RTX 3050 4GB | Mixed Precision | DINOv2 Frozen")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    base_dir = Path(__file__).parent.parent
    ck_dir = base_dir / CONFIG['checkpoint_dir']
    ck_dir.mkdir(exist_ok=True)

    # -------------------------------------------------
    # 1. Cargar datos
    # -------------------------------------------------
    print("\n[1/4] CARGANDO DATOS")
    data_dir = Path(CONFIG['data_dir'])

    train_dataset = PatchDataset(
        data_dir / 'train_patches.npy',
        data_dir / 'train_proportions.npy'
    )
    val_dataset = PatchDataset(
        data_dir / 'val_patches.npy',
        data_dir / 'val_proportions.npy'
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )

    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")

    # -------------------------------------------------
    # 2. Crear modelo
    # -------------------------------------------------
    print("\n[2/4] CREANDO MODELO")

    model = DINOv2DeepSet(
        dinov2_model=CONFIG['dinov2_model'],
        freeze_backbone=CONFIG['freeze_backbone'],
        input_channels=CONFIG['input_channels'],
        feature_dim=CONFIG['feature_dim'],
        hidden_dims=CONFIG['hidden_dims'],
        num_classes=CONFIG['num_classes'],
        aggregation=CONFIG['aggregation'],
        dropout=CONFIG['dropout']
    )

    # Cargar pesos del checkpoint anterior (transfer learning)
    pretrained_path = base_dir / CONFIG['pretrained_checkpoint']
    if pretrained_path.exists():
        print(f"\n  Cargando pesos previos: {pretrained_path}")
        ck = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(ck['model_state_dict'])
        prev_r2 = ck.get('best_val_r2', 'N/A')
        print(f"  Checkpoint anterior: R2={prev_r2:.4f}")
    else:
        print(f"  Sin checkpoint previo, entrenando desde cero")

    model.to(device)

    # Contar parametros entrenables
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Parametros: {total:,} total, {trainable:,} entrenables")

    # -------------------------------------------------
    # 3. Configurar entrenamiento
    # -------------------------------------------------
    print("\n[3/4] CONFIGURANDO ENTRENAMIENTO")

    criterion = HybridLoss(alpha=CONFIG['loss_alpha'])
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG['lr'],
        weight_decay=CONFIG['weight_decay']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=CONFIG['lr_patience'],
        factor=CONFIG['lr_factor'],
    )
    scaler = GradScaler() if CONFIG['use_amp'] else None

    print(f"  LR: {CONFIG['lr']}")
    print(f"  Batch size: {CONFIG['batch_size']}")
    print(f"  Epochs: {CONFIG['epochs']}")
    print(f"  Early stopping: patience={CONFIG['patience']}")
    print(f"  Mixed precision: {CONFIG['use_amp']}")

    # -------------------------------------------------
    # 4. Entrenar
    # -------------------------------------------------
    print("\n[4/4] ENTRENANDO")
    print("=" * 70)

    best_r2 = -float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_r2': [], 'val_rmse': []}

    for epoch in range(1, CONFIG['epochs'] + 1):
        t0 = time.time()

        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, CONFIG['use_amp']
        )

        # Validate
        val_loss, val_r2, val_rmse, val_mae, _, _ = validate(
            model, val_loader, criterion, device, CONFIG['use_amp']
        )

        # Scheduler
        scheduler.step(val_r2)

        # History
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_r2'].append(float(val_r2))
        history['val_rmse'].append(float(val_rmse))

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]['lr']

        # Log
        marker = ''
        if val_r2 > best_r2:
            best_r2 = val_r2
            patience_counter = 0
            marker = ' *BEST*'

            # Guardar mejor modelo
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_r2': best_r2,
                'val_rmse': val_rmse,
                'val_mae': val_mae,
                'history': history,
                'config': CONFIG,
            }, ck_dir / CONFIG['checkpoint_name'])
        else:
            patience_counter += 1

        print(f"  Ep {epoch:02d}/{CONFIG['epochs']} | "
              f"TrLoss={train_loss:.4f} | "
              f"VlLoss={val_loss:.4f} | "
              f"R2={val_r2:.4f} | "
              f"RMSE={val_rmse:.4f} | "
              f"LR={lr_now:.1e} | "
              f"{elapsed:.0f}s{marker}")

        # Early stopping
        if patience_counter >= CONFIG['patience']:
            print(f"\n  Early stopping en epoca {epoch} (sin mejora por {CONFIG['patience']} epocas)")
            break

        # Checkpoint periodico cada 5 epocas
        if epoch % 5 == 0:
            periodic_name = f'dinov2_v3_ep{epoch:02d}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_r2': best_r2,
                'val_r2': float(val_r2),
                'val_rmse': float(val_rmse),
                'history': history,
                'config': CONFIG,
            }, ck_dir / periodic_name)
            print(f"  [Checkpoint guardado: {periodic_name}]")

        # VRAM info cada 10 epocas
        if epoch % 10 == 0 and device.type == 'cuda':
            mem = torch.cuda.max_memory_allocated() / 1024**3
            print(f"  [VRAM pico: {mem:.2f} GB]")

    # -------------------------------------------------
    # Evaluacion final
    # -------------------------------------------------
    print("\n" + "=" * 70)
    print("  ENTRENAMIENTO COMPLETADO")
    print("=" * 70)

    # Cargar mejor modelo
    best_ck = torch.load(ck_dir / CONFIG['checkpoint_name'], map_location=device, weights_only=False)
    model.load_state_dict(best_ck['model_state_dict'])

    # Evaluar en validacion
    _, final_r2, final_rmse, final_mae, y_pred, y_true = validate(
        model, val_loader, criterion, device, CONFIG['use_amp']
    )

    print(f"\n  Mejor modelo (epoca {best_ck['epoch']}):")
    print(f"    R2 global:  {final_r2:.4f}")
    print(f"    RMSE:       {final_rmse:.4f}")
    print(f"    MAE:        {final_mae:.4f}")

    # Metricas por clase
    print(f"\n  Por clase:")
    for i, name in enumerate(CONFIG['class_names']):
        pred_c = y_pred[:, i]
        true_c = y_true[:, i]
        ss_res = ((pred_c - true_c) ** 2).sum()
        ss_tot = ((true_c - true_c.mean()) ** 2).sum()
        r2_c = 1 - ss_res / (ss_tot + 1e-8)
        rmse_c = np.sqrt(((pred_c - true_c) ** 2).mean())
        print(f"    {name:<14}: R2={r2_c:.4f}, RMSE={rmse_c:.4f}, "
              f"mean_pred={pred_c.mean():.3f}, mean_true={true_c.mean():.3f}")

    print(f"\n  Checkpoint: {ck_dir / CONFIG['checkpoint_name']}")
    print(f"  (vs anterior: R2=0.8417)")
    print("=" * 70)

    # Guardar tambien el ultimo modelo
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'best_val_r2': best_r2,
        'history': history,
        'config': CONFIG,
    }, ck_dir / 'dinov2_v3_last.pt')
    print(f"  Ultimo modelo: {ck_dir / 'dinov2_v3_last.pt'}")


if __name__ == '__main__':
    main()
