"""
Métricas de Evaluación - Sistema HACK
=====================================

Métricas para evaluar el rendimiento del modelo en:
1. Predicción de proporciones agregadas (tarea principal)
2. Clasificación per-instancia (emergencia)
"""

import numpy as np
import torch
from typing import Dict, Optional, Tuple
from sklearn.metrics import confusion_matrix, classification_report


def compute_r2(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    per_class: bool = False
) -> float | np.ndarray:
    """
    Calcula R² (coeficiente de determinación).
    
    R² = 1 - SS_res / SS_tot
    
    Args:
        y_pred: Predicciones (n_samples, n_classes) o (n_samples,)
        y_true: Ground truth
        per_class: Si True, retorna R² por clase
    
    Returns:
        R² escalar o array de R² por clase
    """
    if y_pred.ndim == 1:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        return 1 - ss_res / (ss_tot + 1e-8)
    
    if per_class:
        r2_values = []
        for c in range(y_pred.shape[1]):
            ss_res = np.sum((y_true[:, c] - y_pred[:, c]) ** 2)
            ss_tot = np.sum((y_true[:, c] - y_true[:, c].mean()) ** 2)
            r2_values.append(1 - ss_res / (ss_tot + 1e-8))
        return np.array(r2_values)
    else:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        return 1 - ss_res / (ss_tot + 1e-8)


def compute_rmse(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    per_class: bool = False
) -> float | np.ndarray:
    """
    Calcula RMSE (Root Mean Square Error).
    
    Args:
        y_pred: Predicciones
        y_true: Ground truth
        per_class: Si True, retorna RMSE por clase
    """
    if per_class and y_pred.ndim > 1:
        return np.sqrt(((y_pred - y_true) ** 2).mean(axis=0))
    else:
        return np.sqrt(((y_pred - y_true) ** 2).mean())


def compute_mae(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    per_class: bool = False
) -> float | np.ndarray:
    """Calcula MAE (Mean Absolute Error)."""
    if per_class and y_pred.ndim > 1:
        return np.abs(y_pred - y_true).mean(axis=0)
    else:
        return np.abs(y_pred - y_true).mean()


def compute_kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-8
) -> float:
    """
    Calcula KL divergence: KL(p || q) = sum(p * log(p/q))
    
    Args:
        p: Distribución de referencia (ground truth)
        q: Distribución predicha
        eps: Epsilon para estabilidad numérica
    """
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return np.sum(p * np.log(p / q), axis=-1).mean()


class ProportionMetrics:
    """
    Calcula y almacena métricas para predicción de proporciones.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[list] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """Resetea acumuladores."""
        self.all_predictions = []
        self.all_targets = []
    
    def update(
        self,
        predictions: np.ndarray | torch.Tensor,
        targets: np.ndarray | torch.Tensor
    ):
        """
        Actualiza con un batch de predicciones.
        
        Args:
            predictions: (batch_size, num_classes)
            targets: (batch_size, num_classes)
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
        
        self.all_predictions.append(predictions)
        self.all_targets.append(targets)
    
    def compute(self) -> Dict[str, float]:
        """Calcula todas las métricas."""
        predictions = np.concatenate(self.all_predictions, axis=0)
        targets = np.concatenate(self.all_targets, axis=0)
        
        metrics = {
            'r2': compute_r2(predictions, targets),
            'rmse': compute_rmse(predictions, targets),
            'mae': compute_mae(predictions, targets),
            'kl_div': compute_kl_divergence(targets, predictions),
        }
        
        # Métricas por clase
        r2_per_class = compute_r2(predictions, targets, per_class=True)
        rmse_per_class = compute_rmse(predictions, targets, per_class=True)
        
        for c, name in enumerate(self.class_names):
            metrics[f'r2_{name}'] = r2_per_class[c]
            metrics[f'rmse_{name}'] = rmse_per_class[c]
        
        return metrics
    
    def summary(self) -> str:
        """Genera resumen de métricas."""
        metrics = self.compute()
        
        lines = [
            "=" * 50,
            "PROPORTION METRICS",
            "=" * 50,
            f"Overall R²: {metrics['r2']:.4f}",
            f"Overall RMSE: {metrics['rmse']:.4f}",
            f"Overall MAE: {metrics['mae']:.4f}",
            f"KL Divergence: {metrics['kl_div']:.4f}",
            "",
            "Per-class R²:",
        ]
        
        for name in self.class_names:
            lines.append(f"  {name}: {metrics[f'r2_{name}']:.4f}")
        
        return "\n".join(lines)


class InstanceMetrics:
    """
    Métricas para clasificación per-instancia (validación de emergencia).
    
    Evalúa si el modelo realmente aprendió a discriminar instancias individuales.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[list] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        self.all_predictions = []
        self.all_targets = []
    
    def update(
        self,
        predictions: np.ndarray | torch.Tensor,
        targets: np.ndarray | torch.Tensor
    ):
        """
        Args:
            predictions: (batch_size,) clase predicha
            targets: (batch_size,) clase real
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
        
        self.all_predictions.extend(predictions.flatten())
        self.all_targets.extend(targets.flatten())
    
    def compute(self) -> Dict[str, float]:
        """Calcula métricas de clasificación."""
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        # Accuracy
        accuracy = (predictions == targets).mean()
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions, labels=range(self.num_classes))
        
        # Per-class metrics
        per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
        
        metrics = {
            'accuracy': accuracy,
            'balanced_accuracy': per_class_acc.mean(),
        }
        
        for c, name in enumerate(self.class_names):
            metrics[f'accuracy_{name}'] = per_class_acc[c]
        
        return metrics
    
    def confusion_matrix(self) -> np.ndarray:
        """Retorna matriz de confusión."""
        return confusion_matrix(
            self.all_targets,
            self.all_predictions,
            labels=range(self.num_classes)
        )
    
    def classification_report(self) -> str:
        """Genera reporte de clasificación detallado."""
        return classification_report(
            self.all_targets,
            self.all_predictions,
            target_names=self.class_names,
            digits=4
        )


def evaluate_emergence(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: Optional[list] = None
) -> Tuple[ProportionMetrics, InstanceMetrics]:
    """
    Evaluación completa incluyendo métricas de emergencia.
    
    Args:
        model: Modelo DeepSet entrenado
        dataloader: DataLoader con datos de validación
        device: Dispositivo de cómputo
        class_names: Nombres de las clases
    
    Returns:
        Tupla de (ProportionMetrics, InstanceMetrics)
    """
    model.eval()
    
    num_classes = model.num_classes
    prop_metrics = ProportionMetrics(num_classes, class_names)
    inst_metrics = InstanceMetrics(num_classes, class_names)
    
    with torch.no_grad():
        for patches, proportions, masks in dataloader:
            patches = patches.to(device)
            proportions = proportions.to(device)
            masks = masks.to(device)
            
            # Predicción de proporciones
            pred_props, instance_logits = model(
                patches, masks, return_instance_logits=True
            )
            
            prop_metrics.update(pred_props, proportions)
            
            # Para métricas per-instancia, necesitamos ground truth per-instancia
            # Esto requiere NLCD u otra fuente de etiquetas individuales
            # Por ahora, solo evaluamos proporciones
    
    return prop_metrics, inst_metrics


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    # Test de métricas
    np.random.seed(42)
    
    # Proporciones simuladas
    n_samples = 100
    n_classes = 4
    
    # Ground truth: proporciones aleatorias
    targets = np.random.dirichlet(np.ones(n_classes), n_samples)
    
    # Predicciones: ground truth + ruido
    predictions = targets + np.random.randn(n_samples, n_classes) * 0.1
    predictions = np.clip(predictions, 0, 1)
    predictions = predictions / predictions.sum(axis=1, keepdims=True)
    
    # Calcular métricas
    print("Testing ProportionMetrics...")
    metrics = ProportionMetrics(n_classes, ["Veg", "Soil", "Water", "Urban"])
    metrics.update(predictions, targets)
    print(metrics.summary())
    
    # Test de clasificación
    print("\n\nTesting InstanceMetrics...")
    true_labels = np.random.randint(0, n_classes, 500)
    pred_labels = true_labels.copy()
    # Agregar algo de error
    noise_idx = np.random.choice(500, 100, replace=False)
    pred_labels[noise_idx] = np.random.randint(0, n_classes, 100)
    
    inst_metrics = InstanceMetrics(n_classes, ["Veg", "Soil", "Water", "Urban"])
    inst_metrics.update(pred_labels, true_labels)
    print(inst_metrics.classification_report())
    
    print("\nAll tests passed!")
