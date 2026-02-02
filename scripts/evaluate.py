"""
Script de Evaluación - Sistema HACK
===================================

Evalúa el modelo entrenado en el conjunto de test.

Uso:
    python evaluate.py --checkpoint checkpoints/best_model.pt --data data/processed/
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

# Agregar directorio padre al path
sys.path.append(str(Path(__file__).parent.parent))

from models.deepset import DeepSetModel
from utils.dataset import SpectralUnmixingDataset, BagCollator
from utils.metrics import ProportionMetrics
from torch.utils.data import DataLoader


def load_model(checkpoint_path: str, device: torch.device) -> DeepSetModel:
    """Carga modelo desde checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    model = DeepSetModel(
        backbone=config['model']['backbone'],
        pretrained=False,
        input_channels=config['preprocessing'].get('channels', 4),
        feature_dim=config['model']['feature_dim'],
        hidden_dims=config['model']['head']['hidden_dims'],
        num_classes=config['classes']['num_classes'],
        aggregation=config['model'].get('aggregation', 'mean'),
        dropout=0.0  # Sin dropout en evaluación
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, config


@torch.no_grad()
def evaluate(
    model: DeepSetModel,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list
) -> dict:
    """Evalúa el modelo y retorna métricas."""
    
    metrics_calculator = ProportionMetrics(len(class_names), class_names)
    
    all_preds = []
    all_targets = []
    
    for patches, proportions, masks in dataloader:
        patches = patches.to(device)
        masks = masks.to(device)
        
        predictions = model(patches, masks)
        
        metrics_calculator.update(predictions, proportions)
        all_preds.append(predictions.cpu().numpy())
        all_targets.append(proportions.numpy())
    
    metrics = metrics_calculator.compute()
    
    return metrics, np.vstack(all_preds), np.vstack(all_targets)


def plot_results(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: list,
    output_path: str
):
    """Genera gráficos de resultados."""
    n_classes = len(class_names)
    
    fig, axes = plt.subplots(2, n_classes, figsize=(4*n_classes, 8))
    
    for c, name in enumerate(class_names):
        # Scatter plot
        ax = axes[0, c]
        ax.scatter(targets[:, c], predictions[:, c], alpha=0.5, s=10)
        ax.plot([0, 1], [0, 1], 'r--', label='Ideal')
        ax.set_xlabel(f'True {name}')
        ax.set_ylabel(f'Predicted {name}')
        ax.set_title(f'{name}')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Histograma de errores
        ax = axes[1, c]
        errors = predictions[:, c] - targets[:, c]
        ax.hist(errors, bins=30, edgecolor='black')
        ax.axvline(0, color='r', linestyle='--')
        ax.set_xlabel('Error')
        ax.set_ylabel('Count')
        ax.set_title(f'{name} Error Distribution')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate HACK model")
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to processed data directory')
    parser.add_argument('--split', type=str, default='test',
                        help='Data split to evaluate (train/val/test)')
    parser.add_argument('--output', type=str, default='evaluation_results',
                        help='Output directory for results')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Cargar modelo
    print(f"Loading model from {args.checkpoint}")
    model, config = load_model(args.checkpoint, device)
    
    # Crear dataloader
    dataset = SpectralUnmixingDataset(
        data_dir=args.data,
        split=args.split,
        max_instances=64
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=BagCollator(max_instances=64),
        num_workers=4
    )
    
    # Evaluar
    class_names = config['classes'].get('names', 
                                        [f"Class_{i}" for i in range(config['classes']['num_classes'])])
    
    print(f"\nEvaluating on {args.split} set ({len(dataset)} samples)...")
    metrics, predictions, targets = evaluate(model, dataloader, device, class_names)
    
    # Mostrar resultados
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nOverall R²: {metrics['r2']:.4f}")
    print(f"Overall RMSE: {metrics['rmse']:.4f}")
    print(f"Overall MAE: {metrics['mae']:.4f}")
    
    print("\nPer-class R²:")
    for name in class_names:
        print(f"  {name}: {metrics[f'r2_{name}']:.4f}")
    
    # Guardar resultados
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Métricas
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to {output_dir / 'metrics.json'}")
    
    # Predicciones
    np.savez(
        output_dir / "predictions.npz",
        predictions=predictions,
        targets=targets
    )
    print(f"Saved predictions to {output_dir / 'predictions.npz'}")
    
    # Gráficos
    plot_results(
        predictions, targets, class_names,
        str(output_dir / "results_plot.png")
    )
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
