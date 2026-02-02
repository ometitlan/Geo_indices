"""
Ejemplo 1: Entrenamiento Básico del Modelo HACK
================================================

Este script muestra cómo entrenar el modelo DeepSet desde cero
con datos sintéticos para demostración.

Uso:
    python examples/01_entrenamiento_basico.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os

# Agregar path del proyecto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.deepset import DeepSetModel, ProportionLoss


def crear_datos_sinteticos(n_samples=500, n_instances=16, n_channels=4,
                           patch_size=32, n_classes=4):
    """
    Crea datos sintéticos para demostración.

    En la práctica, estos datos vendrían de imágenes satelitales reales.
    """
    print("Generando datos sintéticos...")

    # Patches aleatorios (simulando imágenes satelitales)
    patches = np.random.rand(n_samples, n_instances, n_channels,
                             patch_size, patch_size).astype(np.float32)

    # Proporciones aleatorias (deben sumar 1)
    proportions = np.random.dirichlet(np.ones(n_classes), n_samples).astype(np.float32)

    # Máscaras (todos los patches son válidos)
    masks = np.ones((n_samples, n_instances), dtype=np.float32)

    return patches, proportions, masks


def entrenar_epoca(model, dataloader, criterion, optimizer, device):
    """Entrena el modelo por una época."""
    model.train()
    total_loss = 0

    for patches, targets, masks in dataloader:
        patches = patches.to(device)
        targets = targets.to(device)
        masks = masks.to(device)

        # Forward pass
        optimizer.zero_grad()
        predictions = model(patches, masks)
        loss = criterion(predictions, targets)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluar(model, dataloader, criterion, device):
    """Evalúa el modelo en un conjunto de datos."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for patches, targets, masks in dataloader:
            patches = patches.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            predictions = model(patches, masks)
            loss = criterion(predictions, targets)

            total_loss += loss.item()
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    # Calcular R²
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)

    ss_res = np.sum((all_targets - all_preds) ** 2)
    ss_tot = np.sum((all_targets - all_targets.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    return total_loss / len(dataloader), r2


def main():
    # =====================
    # Configuración
    # =====================
    CONFIG = {
        'n_samples': 500,
        'n_instances': 16,
        'n_channels': 4,
        'patch_size': 32,
        'n_classes': 4,
        'batch_size': 32,
        'epochs': 20,
        'lr': 0.001,
        'train_split': 0.8
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo: {device}")

    # =====================
    # Crear datos
    # =====================
    patches, proportions, masks = crear_datos_sinteticos(
        n_samples=CONFIG['n_samples'],
        n_instances=CONFIG['n_instances'],
        n_channels=CONFIG['n_channels'],
        patch_size=CONFIG['patch_size'],
        n_classes=CONFIG['n_classes']
    )

    # Convertir a tensores
    patches_t = torch.from_numpy(patches)
    proportions_t = torch.from_numpy(proportions)
    masks_t = torch.from_numpy(masks)

    # Split train/val
    n_train = int(len(patches) * CONFIG['train_split'])

    train_dataset = TensorDataset(
        patches_t[:n_train], proportions_t[:n_train], masks_t[:n_train]
    )
    val_dataset = TensorDataset(
        patches_t[n_train:], proportions_t[n_train:], masks_t[n_train:]
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'])

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # =====================
    # Crear modelo
    # =====================
    print("\nCreando modelo DeepSet...")
    model = DeepSetModel(
        backbone='resnet18',
        pretrained=True,
        input_channels=CONFIG['n_channels'],
        feature_dim=512,
        hidden_dims=[256, 128],
        num_classes=CONFIG['n_classes'],
        aggregation='mean',
        dropout=0.3
    )
    model = model.to(device)

    # Contar parámetros
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parámetros entrenables: {n_params:,}")

    # =====================
    # Configurar entrenamiento
    # =====================
    criterion = ProportionLoss(loss_type='hybrid', alpha=0.3)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # =====================
    # Entrenamiento
    # =====================
    print("\n" + "="*50)
    print("ENTRENAMIENTO")
    print("="*50)

    best_r2 = -float('inf')

    for epoch in range(1, CONFIG['epochs'] + 1):
        # Entrenar
        train_loss = entrenar_epoca(model, train_loader, criterion, optimizer, device)

        # Evaluar
        val_loss, val_r2 = evaluar(model, val_loader, criterion, device)

        # Scheduler
        scheduler.step(val_loss)

        # Logging
        print(f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val R²: {val_r2:.4f}")

        # Guardar mejor modelo
        if val_r2 > best_r2:
            best_r2 = val_r2
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_r2': best_r2,
            }, 'mejor_modelo_demo.pt')
            print(f"  → Nuevo mejor modelo guardado (R² = {best_r2:.4f})")

    print("\n" + "="*50)
    print(f"Entrenamiento completado. Mejor R²: {best_r2:.4f}")
    print("="*50)

    # =====================
    # Demostración de inferencia
    # =====================
    print("\n" + "="*50)
    print("DEMOSTRACIÓN DE INFERENCIA")
    print("="*50)

    model.eval()
    with torch.no_grad():
        # Tomar un ejemplo del conjunto de validación
        sample_patches = patches_t[n_train:n_train+1].to(device)
        sample_mask = masks_t[n_train:n_train+1].to(device)
        sample_target = proportions_t[n_train:n_train+1]

        prediction = model(sample_patches, sample_mask)

        print("\nEjemplo de predicción:")
        print(f"  Proporciones reales:    {sample_target[0].numpy()}")
        print(f"  Proporciones predichas: {prediction[0].cpu().numpy()}")

        clases = ['Vegetación', 'Suelo', 'Agua', 'Urbano']
        print("\nDesglose por clase:")
        for i, clase in enumerate(clases):
            real = sample_target[0, i].item()
            pred = prediction[0, i].item()
            print(f"  {clase:12s}: Real={real:.2%}, Pred={pred:.2%}, Error={abs(real-pred):.2%}")


if __name__ == '__main__':
    main()
