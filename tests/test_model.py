"""
Tests Unitarios - Sistema HACK
==============================

Ejecutar con: pytest tests/ -v
"""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path

# Agregar directorio padre al path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================================
# Tests del Modelo
# ============================================================================

class TestDeepSetModel:
    """Tests para la arquitectura DeepSet."""
    
    @pytest.fixture
    def model(self):
        """Crea modelo para tests."""
        from models.deepset import DeepSetModel
        return DeepSetModel(
            backbone="resnet18",
            pretrained=False,
            input_channels=4,
            feature_dim=256,
            hidden_dims=[128, 64],
            num_classes=4,
            aggregation="mean"
        )
    
    def test_model_creation(self, model):
        """Verifica que el modelo se crea correctamente."""
        assert model is not None
        assert model.num_classes == 4
    
    def test_forward_pass(self, model):
        """Verifica forward pass con diferentes tamaños de batch."""
        model.eval()
        
        # Test con diferentes configuraciones
        configs = [
            (1, 8, 4, 32, 32),   # batch=1, 8 instancias
            (4, 16, 4, 32, 32),  # batch=4, 16 instancias
            (2, 32, 4, 32, 32),  # batch=2, 32 instancias
        ]
        
        for batch_size, num_inst, channels, h, w in configs:
            x = torch.randn(batch_size, num_inst, channels, h, w)
            mask = torch.ones(batch_size, num_inst, dtype=torch.bool)
            
            with torch.no_grad():
                output = model(x, mask)
            
            assert output.shape == (batch_size, 4), f"Shape mismatch for config {configs}"
            assert torch.allclose(output.sum(dim=1), torch.ones(batch_size), atol=1e-5), \
                "Output should sum to 1 (valid probability distribution)"
    
    def test_output_is_probability(self, model):
        """Verifica que la salida sea una distribución de probabilidad válida."""
        model.eval()
        x = torch.randn(4, 16, 4, 32, 32)
        
        with torch.no_grad():
            output = model(x)
        
        # Debe ser no-negativo
        assert (output >= 0).all(), "Probabilities must be non-negative"
        
        # Debe sumar 1
        assert torch.allclose(output.sum(dim=1), torch.ones(4), atol=1e-5), \
            "Probabilities must sum to 1"
    
    def test_permutation_invariance(self, model):
        """Verifica que el modelo sea invariante a permutaciones."""
        model.eval()
        
        x = torch.randn(1, 16, 4, 32, 32)
        
        # Permutación aleatoria de instancias
        perm = torch.randperm(16)
        x_permuted = x[:, perm, :, :, :]
        
        with torch.no_grad():
            out_original = model(x)
            out_permuted = model(x_permuted)
        
        assert torch.allclose(out_original, out_permuted, atol=1e-5), \
            "Model should be permutation invariant"
    
    def test_variable_bag_size(self, model):
        """Verifica que el modelo maneje bags de tamaño variable con máscaras."""
        model.eval()
        
        # Bag con 16 instancias pero solo 10 válidas
        x = torch.randn(1, 16, 4, 32, 32)
        mask = torch.zeros(1, 16, dtype=torch.bool)
        mask[0, :10] = True
        
        with torch.no_grad():
            output = model(x, mask)
        
        assert output.shape == (1, 4)
        assert torch.allclose(output.sum(dim=1), torch.ones(1), atol=1e-5)
    
    def test_predict_instance(self, model):
        """Verifica predicción de instancias individuales."""
        model.eval()
        
        x = torch.randn(8, 4, 32, 32)  # 8 patches individuales
        
        with torch.no_grad():
            output = model.predict_instance(x)
        
        assert output.shape == (8, 4)
        assert (output >= 0).all()
        assert torch.allclose(output.sum(dim=1), torch.ones(8), atol=1e-5)
    
    def test_backward_pass(self, model):
        """Verifica que los gradientes fluyen correctamente."""
        x = torch.randn(2, 8, 4, 32, 32, requires_grad=True)
        target = torch.softmax(torch.randn(2, 4), dim=-1)
        
        output = model(x)
        loss = ((output - target) ** 2).mean()
        loss.backward()
        
        # Verificar que hay gradientes
        assert x.grad is not None
        assert x.grad.shape == x.shape


class TestProportionLoss:
    """Tests para funciones de pérdida."""
    
    def test_hybrid_loss(self):
        """Verifica pérdida híbrida."""
        from models.deepset import ProportionLoss
        
        loss_fn = ProportionLoss(loss_type="hybrid", alpha=0.3)
        
        pred = torch.softmax(torch.randn(4, 4), dim=-1)
        target = torch.softmax(torch.randn(4, 4), dim=-1)
        
        loss = loss_fn(pred, target)
        
        assert loss.shape == ()  # Escalar
        assert loss >= 0  # No negativo
        assert not torch.isnan(loss)  # No NaN
    
    def test_loss_types(self):
        """Verifica diferentes tipos de pérdida."""
        from models.deepset import ProportionLoss
        
        pred = torch.softmax(torch.randn(4, 4), dim=-1)
        target = torch.softmax(torch.randn(4, 4), dim=-1)
        
        for loss_type in ["kl", "rmse", "mse", "hybrid"]:
            loss_fn = ProportionLoss(loss_type=loss_type)
            loss = loss_fn(pred, target)
            
            assert not torch.isnan(loss), f"NaN loss for {loss_type}"
            assert loss >= 0, f"Negative loss for {loss_type}"
    
    def test_perfect_prediction(self):
        """Verifica que pérdida sea cercana a 0 para predicción perfecta."""
        from models.deepset import ProportionLoss
        
        target = torch.softmax(torch.randn(4, 4), dim=-1)
        pred = target.clone()
        
        for loss_type in ["rmse", "mse"]:
            loss_fn = ProportionLoss(loss_type=loss_type)
            loss = loss_fn(pred, target)
            
            assert loss < 1e-6, f"Loss should be ~0 for perfect prediction ({loss_type})"


# ============================================================================
# Tests del Dataset
# ============================================================================

class TestSyntheticDataset:
    """Tests para el dataset sintético."""
    
    @pytest.fixture
    def dataset(self):
        """Crea dataset sintético."""
        from utils.dataset import SyntheticSpectralDataset
        return SyntheticSpectralDataset(
            num_samples=50,
            num_classes=4,
            min_instances=8,
            max_instances=32,
            patch_size=32,
            channels=4,
            seed=42
        )
    
    def test_dataset_length(self, dataset):
        """Verifica longitud del dataset."""
        assert len(dataset) == 50
    
    def test_getitem_shapes(self, dataset):
        """Verifica shapes de __getitem__."""
        patches, proportions, mask = dataset[0]
        
        assert patches.shape == (32, 4, 32, 32)  # max_instances, C, H, W
        assert proportions.shape == (4,)
        assert mask.shape == (32,)
        assert mask.dtype == torch.bool
    
    def test_proportions_are_valid(self, dataset):
        """Verifica que proporciones sean distribuciones válidas."""
        for i in range(len(dataset)):
            _, proportions, _ = dataset[i]
            
            assert (proportions >= 0).all(), f"Negative proportion at index {i}"
            assert torch.isclose(proportions.sum(), torch.tensor(1.0), atol=1e-5), \
                f"Proportions don't sum to 1 at index {i}"
    
    def test_mask_consistency(self, dataset):
        """Verifica consistencia de la máscara con patches reales."""
        for i in range(min(10, len(dataset))):
            patches, _, mask = dataset[i]
            
            # Los patches con máscara=True no deberían ser todos ceros
            valid_patches = patches[mask]
            assert valid_patches.abs().sum() > 0, \
                f"Valid patches should not be all zeros at index {i}"


class TestBagCollator:
    """Tests para el collator de batches."""
    
    def test_collator(self):
        """Verifica que el collator funcione correctamente."""
        from utils.dataset import SyntheticSpectralDataset, BagCollator
        from torch.utils.data import DataLoader
        
        dataset = SyntheticSpectralDataset(num_samples=20, max_instances=16)
        collator = BagCollator(max_instances=16)
        loader = DataLoader(dataset, batch_size=4, collate_fn=collator)
        
        for patches, proportions, masks in loader:
            assert patches.shape[0] == 4  # batch size
            assert patches.shape[1] == 16  # max_instances
            assert proportions.shape == (4, 4)
            assert masks.shape == (4, 16)
            break


# ============================================================================
# Tests de Métricas
# ============================================================================

class TestMetrics:
    """Tests para funciones de métricas."""
    
    def test_r2_perfect(self):
        """Verifica R² = 1 para predicción perfecta."""
        from utils.metrics import compute_r2
        
        y = np.random.rand(100, 4)
        r2 = compute_r2(y, y)
        
        assert np.isclose(r2, 1.0, atol=1e-5)
    
    def test_r2_range(self):
        """Verifica que R² esté en rango razonable."""
        from utils.metrics import compute_r2
        
        y_true = np.random.rand(100, 4)
        y_pred = y_true + np.random.randn(100, 4) * 0.1
        
        r2 = compute_r2(y_pred, y_true)
        
        # R² puede ser negativo para predicciones muy malas, pero típicamente > 0
        assert r2 <= 1.0
    
    def test_r2_per_class(self):
        """Verifica R² por clase."""
        from utils.metrics import compute_r2
        
        y_true = np.random.rand(100, 4)
        y_pred = y_true + np.random.randn(100, 4) * 0.1
        
        r2_per_class = compute_r2(y_pred, y_true, per_class=True)
        
        assert r2_per_class.shape == (4,)
        assert (r2_per_class <= 1.0).all()
    
    def test_rmse(self):
        """Verifica RMSE."""
        from utils.metrics import compute_rmse
        
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        
        rmse = compute_rmse(y_pred, y_true)
        
        assert rmse >= 0
        expected = np.sqrt(((y_pred - y_true) ** 2).mean())
        assert np.isclose(rmse, expected)
    
    def test_proportion_metrics_class(self):
        """Verifica clase ProportionMetrics."""
        from utils.metrics import ProportionMetrics
        
        metrics = ProportionMetrics(4, ['A', 'B', 'C', 'D'])
        
        # Añadir datos
        for _ in range(5):
            pred = np.random.dirichlet(np.ones(4), 10)
            target = np.random.dirichlet(np.ones(4), 10)
            metrics.update(pred, target)
        
        results = metrics.compute()
        
        assert 'r2' in results
        assert 'rmse' in results
        assert 'r2_A' in results
        assert results['rmse'] >= 0


# ============================================================================
# Tests de Integración
# ============================================================================

class TestIntegration:
    """Tests de integración end-to-end."""
    
    def test_training_loop(self):
        """Verifica un mini loop de entrenamiento."""
        from models.deepset import DeepSetModel, ProportionLoss
        from utils.dataset import SyntheticSpectralDataset, BagCollator
        from torch.utils.data import DataLoader
        
        # Crear componentes
        model = DeepSetModel(
            backbone="resnet18",
            pretrained=False,
            input_channels=4,
            num_classes=4
        )
        
        dataset = SyntheticSpectralDataset(num_samples=20, max_instances=8)
        loader = DataLoader(
            dataset, 
            batch_size=4, 
            collate_fn=BagCollator(max_instances=8)
        )
        
        loss_fn = ProportionLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Mini entrenamiento
        model.train()
        initial_loss = None
        
        for epoch in range(3):
            for patches, proportions, masks in loader:
                optimizer.zero_grad()
                output = model(patches, masks)
                loss = loss_fn(output, proportions)
                loss.backward()
                optimizer.step()
                
                if initial_loss is None:
                    initial_loss = loss.item()
        
        # El loss debería haber bajado (o al menos no explotar)
        assert loss.item() < initial_loss * 2, "Loss should not explode during training"
        assert not torch.isnan(loss), "Loss should not be NaN"


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
