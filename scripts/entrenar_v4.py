# Entrenar DINOv2+DeepSet v4 - datos alineados 224x224 (NAIP-first, area-weighted NLCD)
# GPU: RTX 3050 4GB VRAM - DINOv2 frozen, batch_size=16, mixed precision
# Datos: E:\Nuvopreprocesamiento_de_embonamiento (397K chips, 12 regiones)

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
    # Datos v4 - alineados 224x224 NAIP + area-weighted NLCD
    'data_dir': r'E:\Nuvopreprocesamiento_de_embonamiento',
    'checkpoint_dir': r'E:\nuevoscheckpoints',
    'checkpoint_name': 'dinov2_v4_best.pt',

    # Modelo (misma arquitectura que v3)
    'dinov2_model': 'dinov2_vitb14',
    'freeze_backbone': True,
    'input_channels': 4,
    'feature_dim': 768,
    'hidden_dims': [384, 192],
    'num_classes': 4,
    'aggregation': 'mean',
    'dropout': 0.3,

    # Entrenamiento - RTX 3050 4GB
    # VRAM igual que v3: DINOv2 siempre procesa 224x224
    # (v3 upscaleaba 32->224, ahora entrada ya es 224)
    'batch_size': 16,
    'epochs': 50,
    'lr': 5e-4,
    'weight_decay': 1e-4,
    'patience': 10,           # Early stopping
    'lr_patience': 5,         # ReduceLROnPlateau
    'lr_factor': 0.5,
    'grad_clip': 1.0,
    'use_amp': True,          # Mixed precision
    'num_workers': 0,          # 0 en Windows: evita pickle de memmap grandes

    # Loss
    'loss_alpha': 0.3,        # HybridLoss: alpha*KL + (1-alpha)*RMSE

    # Transfer learning desde v3
    'pretrained_checkpoint': r'E:\nuevoscheckpoints\dinov2_v3_best.pt',

    # Clases
    'class_names': ['Vegetacion', 'Suelo', 'Agua', 'Urbano'],
}


# ============================================================================
# Dataset
# ============================================================================

class ChunkedShuffleSampler(torch.utils.data.Sampler):
    """Sampler que shufflea por chunks para acceso secuencial a disco.

    1. Divide los indices en chunks de tamanio C
    2. Shufflea el orden de los chunks
    3. Dentro de cada chunk, shufflea los indices
    -> Disco lee secuencialmente dentro de cada chunk, pero el orden
       de chunks y la posicion dentro del chunk son aleatorios.
    """

    def __init__(self, n, chunk_size=2000):
        self.n = n
        self.chunk_size = chunk_size

    def __iter__(self):
        # Crear chunks
        indices = np.arange(self.n)
        chunks = [indices[i:i+self.chunk_size]
                  for i in range(0, self.n, self.chunk_size)]

        # Shufflear orden de chunks
        np.random.shuffle(chunks)

        # Shufflear dentro de cada chunk y emitir
        for chunk in chunks:
            np.random.shuffle(chunk)
            yield from chunk.tolist()

    def __len__(self):
        return self.n


class PatchDataset(Dataset):
    """Dataset de parches 224x224 uint8 (1 parche = 1 bag de 1 instancia).

    Usa memmap para lectura lazy. Combinar con ChunkedShuffleSampler
    para acceso semi-secuencial eficiente en HDD.
    """

    def __init__(self, patches_path, proportions_path):
        self.patches = np.load(patches_path, mmap_mode='r')
        self.proportions = np.load(proportions_path)
        self.n = len(self.patches)
        print(f"  Loaded {self.n} samples, shape={self.patches.shape}")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # uint8 -> float32, normalizar a [0, 1]
        patch = torch.from_numpy(self.patches[idx].copy()).float() / 255.0
        props = torch.from_numpy(self.proportions[idx].copy()).float()

        # Formato bag: (1, 4, 224, 224) con mask (1,)
        patch = patch.unsqueeze(0)
        mask = torch.ones(1, dtype=torch.bool)

        return patch, props, mask


# ============================================================================
# Entrenamiento
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp,
                epoch_num=0, total_batches=0):
    model.train()
    total_loss = 0
    n_batches = 0
    t0 = time.time()
    log_every = 500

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

        # Progress logging
        if n_batches % log_every == 0:
            avg_loss = total_loss / n_batches
            elapsed = time.time() - t0
            speed = n_batches / elapsed
            eta = (total_batches - n_batches) / speed if speed > 0 else 0
            print(f"    Ep{epoch_num:02d} batch {n_batches}/{total_batches} | "
                  f"loss={avg_loss:.4f} | "
                  f"{speed:.1f} batch/s | "
                  f"ETA {eta/60:.1f}min")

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
    print("  ENTRENAR DINOv2+DeepSet v4 - DATOS ALINEADOS 224x224")
    print("  12 regiones, 397K chips | NAIP-first + area-weighted NLCD")
    print("  GPU: RTX 3050 4GB | Mixed Precision | DINOv2 Frozen")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    ck_dir = Path(CONFIG['checkpoint_dir'])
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

    train_sampler = ChunkedShuffleSampler(len(train_dataset), chunk_size=2000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        sampler=train_sampler,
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

    # Transfer learning desde v3
    pretrained_path = Path(CONFIG['pretrained_checkpoint'])
    if pretrained_path.exists():
        print(f"\n  Cargando pesos previos (v3): {pretrained_path}")
        ck = torch.load(pretrained_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        prev_r2 = ck.get('best_val_r2', 'N/A')
        prev_epoch = ck.get('epoch', '?')
        print(f"  Checkpoint v3: R2={prev_r2:.4f} (epoch {prev_epoch})")
        print(f"  NOTA: v3 usaba 32x32->224 upscale, v4 usa 224x224 nativo")
    else:
        print(f"  Sin checkpoint previo ({pretrained_path}), entrenando desde cero")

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
    t_start = time.time()

    for epoch in range(1, CONFIG['epochs'] + 1):
        t0 = time.time()

        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, CONFIG['use_amp'],
            epoch_num=epoch, total_batches=len(train_loader)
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
            periodic_name = f'dinov2_v4_ep{epoch:02d}.pt'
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

    total_time = time.time() - t_start

    # -------------------------------------------------
    # Evaluacion final
    # -------------------------------------------------
    print("\n" + "=" * 70)
    print("  ENTRENAMIENTO v4 COMPLETADO")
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

    # Evaluar en test (New Orleans)
    test_patches_path = data_dir / 'test_patches.npy'
    test_props_path = data_dir / 'test_proportions.npy'
    if test_patches_path.exists() and test_props_path.exists():
        print(f"\n  --- EVALUACION EN TEST (New Orleans) ---")
        test_dataset = PatchDataset(test_patches_path, test_props_path)
        test_loader = DataLoader(
            test_dataset,
            batch_size=CONFIG['batch_size'],
            shuffle=False,
            num_workers=CONFIG['num_workers'],
            pin_memory=True
        )
        _, test_r2, test_rmse, test_mae, t_pred, t_true = validate(
            model, test_loader, criterion, device, CONFIG['use_amp']
        )
        print(f"    R2 global:  {test_r2:.4f}")
        print(f"    RMSE:       {test_rmse:.4f}")
        print(f"    MAE:        {test_mae:.4f}")
        print(f"\n    Por clase (test):")
        for i, name in enumerate(CONFIG['class_names']):
            pred_c = t_pred[:, i]
            true_c = t_true[:, i]
            ss_res = ((pred_c - true_c) ** 2).sum()
            ss_tot = ((true_c - true_c.mean()) ** 2).sum()
            r2_c = 1 - ss_res / (ss_tot + 1e-8)
            rmse_c = np.sqrt(((pred_c - true_c) ** 2).mean())
            print(f"      {name:<14}: R2={r2_c:.4f}, RMSE={rmse_c:.4f}")

    print(f"\n  Comparacion con v3:")
    print(f"    v3 val R2:  0.7983 (32x32 upscaled, 108K chips)")
    print(f"    v3 test R2: 0.6031 (New Orleans)")
    print(f"    v4 val R2:  {final_r2:.4f} (224x224 nativo, 294K chips)")

    print(f"\n  Tiempo total: {total_time / 60:.1f} minutos")
    print(f"  Checkpoint: {ck_dir / CONFIG['checkpoint_name']}")
    print("=" * 70)

    # Guardar ultimo modelo
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'best_val_r2': best_r2,
        'history': history,
        'config': CONFIG,
    }, ck_dir / 'dinov2_v4_last.pt')
    print(f"  Ultimo modelo: {ck_dir / 'dinov2_v4_last.pt'}")

    # Guardar historial
    log_dir = Path(__file__).parent.parent / 'logs'
    log_dir.mkdir(exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    history_path = log_dir / f'history_dinov2_v4_{timestamp}.json'
    with open(history_path, 'w') as f:
        json.dump({
            'history': history,
            'config': CONFIG,
            'final_val_r2': float(final_r2),
            'final_val_rmse': float(final_rmse),
            'total_time_min': total_time / 60,
        }, f, indent=2)
    print(f"  Historial: {history_path}")


if __name__ == '__main__':
    main()
