"""
Script de Entrenamiento - Sistema HACK
======================================

Entrena el modelo DeepSet para unmixing espectral.

Uso:
    python train.py --config configs/config.yaml
    python train.py --synthetic  # Para pruebas con datos sintéticos
"""

import os
import sys
import argparse
import yaml
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np

# Agregar directorio padre al path
sys.path.append(str(Path(__file__).parent.parent))

from models.deepset import DeepSetModel, ProportionLoss
from utils.dataset import (
    SpectralUnmixingDataset, 
    SyntheticSpectralDataset,
    BagCollator,
    create_data_loaders
)


class Trainer:
    """
    Clase principal para entrenar el modelo HACK.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = self._setup_device()
        
        # Crear directorios
        self.log_dir = Path(config['logging']['log_dir'])
        self.checkpoint_dir = Path(config['logging']['checkpoint_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Timestamp para este run
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Crear modelo
        self.model = self._create_model()
        self.model = self.model.to(self.device)
        
        # Pérdida y optimizador
        self.criterion = ProportionLoss(
            loss_type=config['training']['loss']['type'],
            alpha=config['training']['loss'].get('alpha', 0.3)
        )
        
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Mixed precision
        self.use_amp = config['hardware'].get('mixed_precision', False)
        self.scaler = GradScaler() if self.use_amp else None
        
        # Métricas
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        
        # Historial
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_r2': [],
            'learning_rate': []
        }
    
    def _setup_device(self) -> torch.device:
        """Configura el dispositivo de cómputo."""
        device_name = self.config['hardware'].get('device', 'cuda')
        
        if device_name == 'cuda' and torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        elif device_name == 'mps' and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("Using Apple Silicon GPU")
        else:
            device = torch.device('cpu')
            print("Using CPU")
        
        return device
    
    def _create_model(self) -> DeepSetModel:
        """Crea el modelo DeepSet."""
        model_config = self.config['model']

        # Detectar número de canales (6 para Sentinel-2, 4 para NAIP)
        input_channels = self.config['preprocessing'].get('channels', 6)

        model = DeepSetModel(
            backbone=model_config['backbone'],
            pretrained=model_config['pretrained'],
            freeze_backbone=model_config.get('freeze_backbone', False),
            input_channels=input_channels,
            feature_dim=model_config['feature_dim'],
            hidden_dims=model_config['head']['hidden_dims'],
            num_classes=self.config['classes']['num_classes'],
            aggregation=model_config.get('aggregation', 'mean'),
            dropout=model_config['head'].get('dropout', 0.3)
        )
        
        # Contar parámetros
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
        
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Crea el optimizador."""
        opt_config = self.config['training']['optimizer']
        lr = self.config['training']['lr']
        
        if opt_config['type'] == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=opt_config.get('weight_decay', 0.01)
            )
        elif opt_config['type'] == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr
            )
        elif opt_config['type'] == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=opt_config.get('weight_decay', 0.01)
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_config['type']}")
        
        return optimizer
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Crea el scheduler de learning rate."""
        sched_config = self.config['training']['scheduler']
        epochs = self.config['training']['epochs']
        
        if sched_config['type'] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=epochs,
                eta_min=sched_config.get('min_lr', 1e-6)
            )
        elif sched_config['type'] == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif sched_config['type'] == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=10
            )
        else:
            scheduler = None
        
        return scheduler
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Entrena una época."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (patches, proportions, masks) in enumerate(dataloader):
            # Mover a dispositivo
            patches = patches.to(self.device)
            proportions = proportions.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    predictions = self.model(patches, masks)
                    loss = self.criterion(predictions, proportions)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config['training'].get('grad_clip'):
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['grad_clip']
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(patches, masks)
                loss = self.criterion(predictions, proportions)
                loss.backward()
                
                # Gradient clipping
                if self.config['training'].get('grad_clip'):
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['grad_clip']
                    )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Log progress
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Valida el modelo."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        for patches, proportions, masks in dataloader:
            patches = patches.to(self.device)
            proportions = proportions.to(self.device)
            masks = masks.to(self.device)
            
            predictions = self.model(patches, masks)
            loss = self.criterion(predictions, proportions)
            
            total_loss += loss.item()
            all_predictions.append(predictions.cpu())
            all_targets.append(proportions.cpu())
        
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Calcular métricas
        metrics = {
            'loss': total_loss / len(dataloader),
            'rmse': self._compute_rmse(all_predictions, all_targets),
            'r2': self._compute_r2(all_predictions, all_targets),
        }
        
        # R2 por clase
        for c in range(all_predictions.shape[1]):
            metrics[f'r2_class_{c}'] = self._compute_r2(
                all_predictions[:, c],
                all_targets[:, c]
            )
        
        return metrics
    
    def _compute_rmse(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calcula RMSE."""
        return torch.sqrt(((pred - target) ** 2).mean()).item()
    
    def _compute_r2(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calcula R² (coeficiente de determinación)."""
        ss_res = ((target - pred) ** 2).sum()
        ss_tot = ((target - target.mean()) ** 2).sum()
        return (1 - ss_res / (ss_tot + 1e-8)).item()
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Guarda checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'config': self.config
        }
        
        # Guardar checkpoint regular
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, path)
        
        # Guardar mejor modelo
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"  Saved best model (val_loss: {self.best_val_loss:.4f})")
        
        # Guardar último
        last_path = self.checkpoint_dir / "last_model.pt"
        torch.save(checkpoint, last_path)
    
    def load_checkpoint(self, path: str):
        """Carga checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        return checkpoint['epoch']
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Loop principal de entrenamiento."""
        epochs = self.config['training']['epochs']
        patience = self.config['training']['early_stopping']['patience']
        
        print(f"\n{'='*60}")
        print(f"Starting training for {epochs} epochs")
        print(f"{'='*60}\n")
        
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            print(f"Epoch {epoch}/{epochs}")
            
            # Entrenar
            train_loss = self.train_epoch(train_loader)
            
            # Validar
            val_metrics = self.validate(val_loader)
            
            # Actualizar scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Guardar historial
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['learning_rate'].append(current_lr)
            
            # Logging
            epoch_time = time.time() - epoch_start
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val R²: {val_metrics['r2']:.4f}")
            print(f"  LR: {current_lr:.6f}")
            print(f"  Time: {epoch_time:.1f}s")
            
            # R2 por clase
            class_names = self.config['classes'].get('names', [f'Class_{i}' for i in range(4)])
            for c, name in enumerate(class_names):
                print(f"  R² {name}: {val_metrics.get(f'r2_class_{c}', 0):.4f}")
            
            # Check best model
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            
            # Guardar checkpoint
            if epoch % self.config['logging'].get('save_every', 10) == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.epochs_without_improvement >= patience:
                print(f"\nEarly stopping after {epoch} epochs")
                break
            
            print()
        
        # Guardar historial
        history_path = self.log_dir / f"history_{self.run_id}.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\nTraining complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train HACK model")
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data for testing')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Cargar configuración
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    # Crear trainer
    trainer = Trainer(config)
    
    # Cargar datos
    if args.synthetic:
        print("Using synthetic dataset for testing...")
        
        train_dataset = SyntheticSpectralDataset(
            num_samples=500,
            num_classes=config['classes']['num_classes'],
            max_instances=64
        )
        val_dataset = SyntheticSpectralDataset(
            num_samples=100,
            num_classes=config['classes']['num_classes'],
            max_instances=64,
            seed=123
        )
        
        collator = BagCollator(max_instances=64)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            collate_fn=collator,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            collate_fn=collator,
            num_workers=0
        )
    else:
        loaders = create_data_loaders(
            data_dir=config['data']['processed_dir'],
            batch_size=config['training']['batch_size'],
            num_workers=config['hardware']['num_workers'],
            max_instances=64
        )
        train_loader = loaders['train']
        val_loader = loaders['val']
    
    # Resumir si se especifica
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
        print(f"Resumed from epoch {start_epoch}")
    
    # Entrenar
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
