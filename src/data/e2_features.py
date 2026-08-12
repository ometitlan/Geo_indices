"""Cached E2 feature dataset with manifest and metadata validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


IDENTITY_FIELDS = ("sample_id", "region", "naip_path", "row", "col", "chip_size")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl_records(path: Path) -> List[Dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def validate_row_identity(
    source_records: Sequence[Dict],
    target_records: Sequence[Dict],
    fields: Sequence[str] = IDENTITY_FIELDS,
) -> None:
    if len(source_records) != len(target_records):
        raise ValueError(
            f"Numero de filas distinto: {len(source_records)} != {len(target_records)}"
        )
    for index, (source, target) in enumerate(zip(source_records, target_records)):
        for field in fields:
            if source.get(field) != target.get(field):
                raise ValueError(
                    f"Fila {index} cambia {field}: "
                    f"{source.get(field)} != {target.get(field)}"
                )


def validate_manifest_compatibility(
    manifest_path: Path,
    target_records: Sequence[Dict],
    metadata: Dict,
    feature_name: str,
    source_manifest_path: Optional[Path] = None,
) -> None:
    expected_hash = metadata.get("manifest_sha256")
    actual_hash = sha256_file(manifest_path)
    if expected_hash == actual_hash:
        return

    source_manifest = source_manifest_path
    if source_manifest is None and metadata.get("manifest"):
        source_manifest = Path(metadata["manifest"]).expanduser()
    if source_manifest is None or not source_manifest.exists():
        raise ValueError(
            f"El manifest no coincide con {feature_name} y no encontre "
            "manifest fuente para validar identidad de filas: "
            f"{actual_hash} != {expected_hash}"
        )

    source_records = load_jsonl_records(source_manifest)
    validate_row_identity(source_records, target_records)


class E2CachedFeatureDataset(Dataset):
    """Return one frozen DINOv3 feature vector and proportion target."""

    def __init__(self, manifest_path: Path, feature_dir: Path):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.feature_dir = Path(feature_dir).expanduser().resolve()
        self.feature_path = self.feature_dir / "features.npy"
        self.metadata_path = self.feature_dir / "metadata.json"

        for path in (self.manifest_path, self.feature_path, self.metadata_path):
            if not path.exists():
                raise FileNotFoundError(path)

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.records: List[Dict] = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError(f"Manifest vacio: {self.manifest_path}")

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.features = np.load(self.feature_path, mmap_mode="r")
        self.targets = np.asarray([record["target"] for record in self.records], dtype=np.float32)
        self.class_names = list(self.records[0]["target_names"])
        self.feature_dim = int(self.features.shape[1])
        self.num_classes = len(self.class_names)
        self._validate()

    def _validate(self) -> None:
        expected_hash = self.metadata.get("manifest_sha256")
        actual_hash = sha256_file(self.manifest_path)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(
                "El manifest no coincide con el usado para extraer features: "
                f"{actual_hash} != {expected_hash}"
            )

        expected_shape = tuple(self.metadata.get("feature_shape", []))
        if expected_shape and tuple(self.features.shape) != expected_shape:
            raise ValueError(
                f"Shape de features inesperado: {self.features.shape} != {expected_shape}"
            )
        if len(self.records) != self.features.shape[0]:
            raise ValueError(
                f"Filas inconsistentes: manifest={len(self.records)} features={self.features.shape[0]}"
            )
        if self.targets.shape != (len(self.records), self.num_classes):
            raise ValueError(f"Shape de targets inesperado: {self.targets.shape}")
        if not np.allclose(self.targets.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Los targets no suman 1")
        metadata_classes = self.metadata.get("class_names")
        if metadata_classes and list(metadata_classes) != self.class_names:
            raise ValueError(
                f"Clases inconsistentes: metadata={metadata_classes} manifest={self.class_names}"
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        feature = torch.tensor(self.features[index], dtype=torch.float32)
        target = torch.from_numpy(self.targets[index])
        return feature, target, index

    def split_indices(
        self,
        validation_regions: Sequence[str],
        test_regions: Sequence[str],
    ) -> Tuple[List[int], List[int], List[int]]:
        validation = set(validation_regions)
        test = set(test_regions)
        overlap = validation & test
        if overlap:
            raise ValueError(f"Regiones repetidas en validation y test: {sorted(overlap)}")

        known = {record["region"] for record in self.records}
        unknown = (validation | test) - known
        if unknown:
            raise ValueError(f"Regiones desconocidas en split: {sorted(unknown)}")

        train_indices: List[int] = []
        validation_indices: List[int] = []
        test_indices: List[int] = []
        for index, record in enumerate(self.records):
            region = record["region"]
            if region in validation:
                validation_indices.append(index)
            elif region in test:
                test_indices.append(index)
            else:
                train_indices.append(index)

        if not train_indices or not validation_indices or not test_indices:
            raise ValueError(
                "El split debe contener train, validation y test no vacios: "
                f"{len(train_indices)}, {len(validation_indices)}, {len(test_indices)}"
            )
        return train_indices, validation_indices, test_indices

    def region_counts(self, indices: Sequence[int]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for index in indices:
            region = self.records[index]["region"]
            counts[region] = counts.get(region, 0) + 1
        return dict(sorted(counts.items()))


class E2CachedTokenDataset(Dataset):
    """Return contextualized DINOv3 tokens and one chip proportion target."""

    def __init__(self, manifest_path: Path, token_dir: Path):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.token_dir = Path(token_dir).expanduser().resolve()
        self.metadata_path = self.token_dir / "metadata.json"

        for path in (self.manifest_path, self.metadata_path):
            if not path.exists():
                raise FileNotFoundError(path)

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.records: List[Dict] = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError(f"Manifest vacio: {self.manifest_path}")

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        token_file = self.metadata.get("token_file", "tokens.npy")
        self.token_path = self.token_dir / token_file
        if not self.token_path.exists():
            raise FileNotFoundError(self.token_path)

        self.tokens = np.load(self.token_path, mmap_mode="r")
        self.targets = np.asarray([record["target"] for record in self.records], dtype=np.float32)
        self.class_names = list(self.records[0]["target_names"])
        self.num_classes = len(self.class_names)
        self.token_count = int(self.tokens.shape[1])
        self.token_dim = int(self.tokens.shape[2])
        self.token_grid = tuple(self.metadata["token_grid"])
        self._validate()

    def _validate(self) -> None:
        expected_hash = self.metadata.get("manifest_sha256")
        actual_hash = sha256_file(self.manifest_path)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(
                "El manifest no coincide con el usado para extraer tokens: "
                f"{actual_hash} != {expected_hash}"
            )
        expected_shape = tuple(self.metadata.get("token_shape", []))
        if expected_shape and tuple(self.tokens.shape) != expected_shape:
            raise ValueError(
                f"Shape de tokens inesperado: {self.tokens.shape} != {expected_shape}"
            )
        if self.tokens.ndim != 3:
            raise ValueError(f"Se esperaban tokens [N,T,D], se obtuvo {self.tokens.shape}")
        if len(self.records) != self.tokens.shape[0]:
            raise ValueError(
                f"Filas inconsistentes: manifest={len(self.records)} tokens={self.tokens.shape[0]}"
            )
        if self.token_grid[0] * self.token_grid[1] != self.token_count:
            raise ValueError(
                f"Grid {self.token_grid} incompatible con {self.token_count} tokens"
            )
        if self.targets.shape != (len(self.records), self.num_classes):
            raise ValueError(f"Shape de targets inesperado: {self.targets.shape}")
        if not np.allclose(self.targets.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Los targets no suman 1")
        metadata_classes = self.metadata.get("class_names")
        if metadata_classes and list(metadata_classes) != self.class_names:
            raise ValueError(
                f"Clases inconsistentes: metadata={metadata_classes} manifest={self.class_names}"
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        tokens = torch.from_numpy(np.array(self.tokens[index], copy=True))
        target = torch.from_numpy(self.targets[index])
        return tokens, target, index

    def split_indices(
        self,
        validation_regions: Sequence[str],
        test_regions: Sequence[str],
    ) -> Tuple[List[int], List[int], List[int]]:
        validation = set(validation_regions)
        test = set(test_regions)
        overlap = validation & test
        if overlap:
            raise ValueError(f"Regiones repetidas en validation y test: {sorted(overlap)}")
        known = {record["region"] for record in self.records}
        unknown = (validation | test) - known
        if unknown:
            raise ValueError(f"Regiones desconocidas en split: {sorted(unknown)}")

        train_indices: List[int] = []
        validation_indices: List[int] = []
        test_indices: List[int] = []
        for index, record in enumerate(self.records):
            region = record["region"]
            if region in validation:
                validation_indices.append(index)
            elif region in test:
                test_indices.append(index)
            else:
                train_indices.append(index)
        if not train_indices or not validation_indices or not test_indices:
            raise ValueError(
                "El split debe contener train, validation y test no vacios: "
                f"{len(train_indices)}, {len(validation_indices)}, {len(test_indices)}"
            )
        return train_indices, validation_indices, test_indices

    def region_counts(self, indices: Sequence[int]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for index in indices:
            region = self.records[index]["region"]
            counts[region] = counts.get(region, 0) + 1
        return dict(sorted(counts.items()))


class E2CachedSpecialTokenDataset(Dataset):
    """Return DINOv3 CLS/register tokens and one chip proportion target."""

    def __init__(self, manifest_path: Path, special_token_dir: Path):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.special_token_dir = Path(special_token_dir).expanduser().resolve()
        self.metadata_path = self.special_token_dir / "metadata.json"

        for path in (self.manifest_path, self.metadata_path):
            if not path.exists():
                raise FileNotFoundError(path)

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.records: List[Dict] = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError(f"Manifest vacio: {self.manifest_path}")

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        special_file = self.metadata.get("special_token_file", "special_tokens.npy")
        self.special_token_path = self.special_token_dir / special_file
        if not self.special_token_path.exists():
            raise FileNotFoundError(self.special_token_path)

        pooler_file = self.metadata.get("pooler_file")
        self.pooler_path = self.special_token_dir / pooler_file if pooler_file else None
        self.special_tokens = np.load(self.special_token_path, mmap_mode="r")
        self.pooler = (
            np.load(self.pooler_path, mmap_mode="r")
            if self.pooler_path and self.pooler_path.exists()
            else None
        )
        self.targets = np.asarray([record["target"] for record in self.records], dtype=np.float32)
        self.class_names = list(self.records[0]["target_names"])
        self.num_classes = len(self.class_names)
        self.special_count = int(self.special_tokens.shape[1])
        self.token_dim = int(self.special_tokens.shape[2])
        self.special_token_names = list(
            self.metadata.get(
                "special_token_names",
                ["cls"] + [f"register_{index}" for index in range(self.special_count - 1)],
            )
        )
        self._validate()

    def _validate(self) -> None:
        expected_hash = self.metadata.get("manifest_sha256")
        actual_hash = sha256_file(self.manifest_path)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(
                "El manifest no coincide con el usado para extraer tokens especiales: "
                f"{actual_hash} != {expected_hash}"
            )
        expected_shape = tuple(self.metadata.get("special_token_shape", []))
        if expected_shape and tuple(self.special_tokens.shape) != expected_shape:
            raise ValueError(
                "Shape de tokens especiales inesperado: "
                f"{self.special_tokens.shape} != {expected_shape}"
            )
        if self.special_tokens.ndim != 3:
            raise ValueError(
                f"Se esperaban tokens especiales [N,T,D], se obtuvo {self.special_tokens.shape}"
            )
        if len(self.records) != self.special_tokens.shape[0]:
            raise ValueError(
                "Filas inconsistentes: "
                f"manifest={len(self.records)} tokens={self.special_tokens.shape[0]}"
            )
        if self.targets.shape != (len(self.records), self.num_classes):
            raise ValueError(f"Shape de targets inesperado: {self.targets.shape}")
        if not np.allclose(self.targets.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Los targets no suman 1")
        metadata_classes = self.metadata.get("class_names")
        if metadata_classes and list(metadata_classes) != self.class_names:
            raise ValueError(
                f"Clases inconsistentes: metadata={metadata_classes} manifest={self.class_names}"
            )
        if len(self.special_token_names) != self.special_count:
            raise ValueError(
                f"Nombres especiales incompatibles: {len(self.special_token_names)} "
                f"!= {self.special_count}"
            )
        if self.pooler is not None:
            expected_pooler_shape = tuple(self.metadata.get("pooler_shape", []))
            if expected_pooler_shape and tuple(self.pooler.shape) != expected_pooler_shape:
                raise ValueError(
                    f"Shape de pooler inesperado: {self.pooler.shape} != {expected_pooler_shape}"
                )
            if self.pooler.shape != (len(self.records), self.token_dim):
                raise ValueError(f"Shape de pooler incompatible: {self.pooler.shape}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        special_tokens = torch.from_numpy(np.array(self.special_tokens[index], copy=True))
        target = torch.from_numpy(self.targets[index])
        return special_tokens, target, index


class E2CachedFullSequenceDataset(E2CachedTokenDataset):
    """Return DINOv3 CLS/register tokens concatenated with spatial tokens."""

    def __init__(
        self,
        manifest_path: Path,
        token_dir: Path,
        special_token_dir: Path,
    ):
        super().__init__(manifest_path, token_dir)
        self.special_dataset = E2CachedSpecialTokenDataset(
            manifest_path=manifest_path,
            special_token_dir=special_token_dir,
        )
        if len(self.special_dataset) != len(self):
            raise ValueError(
                f"Filas inconsistentes: spatial={len(self)} special={len(self.special_dataset)}"
            )
        if self.special_dataset.token_dim != self.token_dim:
            raise ValueError(
                f"Dimensiones incompatibles: spatial={self.token_dim} "
                f"special={self.special_dataset.token_dim}"
            )
        if self.special_dataset.class_names != self.class_names:
            raise ValueError(
                "Clases incompatibles entre spatial y special token datasets: "
                f"{self.class_names} != {self.special_dataset.class_names}"
            )
        self.special_count = self.special_dataset.special_count
        self.sequence_token_count = self.special_count + self.token_count

    def __getitem__(self, index: int):
        spatial_tokens, target, _ = super().__getitem__(index)
        special_tokens, _, _ = self.special_dataset[index]
        full_sequence = torch.cat([special_tokens, spatial_tokens], dim=0)
        return full_sequence, target, index


class E2CachedSplitTokenDataset(Dataset):
    """Return spatial tokens, CLS/register tokens, and one proportion target.

    This dataset is meant for heads that process global/special tokens separately
    from spatial patch tokens. It accepts a target manifest whose taxonomy differs
    from the feature-extraction manifest as long as image row identity is unchanged.
    """

    def __init__(
        self,
        manifest_path: Path,
        token_dir: Path,
        special_token_dir: Path,
        source_manifest_path: Optional[Path] = None,
    ):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.token_dir = Path(token_dir).expanduser().resolve()
        self.special_token_dir = Path(special_token_dir).expanduser().resolve()
        self.source_manifest_path = (
            Path(source_manifest_path).expanduser().resolve()
            if source_manifest_path is not None
            else None
        )
        self.token_metadata_path = self.token_dir / "metadata.json"
        self.special_metadata_path = self.special_token_dir / "metadata.json"

        for path in (
            self.manifest_path,
            self.token_metadata_path,
            self.special_metadata_path,
        ):
            if not path.exists():
                raise FileNotFoundError(path)

        self.records = load_jsonl_records(self.manifest_path)
        self.token_metadata = json.loads(
            self.token_metadata_path.read_text(encoding="utf-8")
        )
        self.special_metadata = json.loads(
            self.special_metadata_path.read_text(encoding="utf-8")
        )

        token_file = self.token_metadata.get("token_file", "tokens.npy")
        special_file = self.special_metadata.get(
            "special_token_file",
            "special_tokens.npy",
        )
        self.token_path = self.token_dir / token_file
        self.special_token_path = self.special_token_dir / special_file
        for path in (self.token_path, self.special_token_path):
            if not path.exists():
                raise FileNotFoundError(path)

        self.tokens = np.load(self.token_path, mmap_mode="r")
        self.special_tokens = np.load(self.special_token_path, mmap_mode="r")
        self.targets = np.asarray(
            [record["target"] for record in self.records],
            dtype=np.float32,
        )
        self.class_names = list(self.records[0]["target_names"])
        self.num_classes = len(self.class_names)
        self.token_count = int(self.tokens.shape[1])
        self.special_count = int(self.special_tokens.shape[1])
        self.token_dim = int(self.tokens.shape[2])
        self.token_grid = tuple(self.token_metadata["token_grid"])
        self.special_token_names = list(
            self.special_metadata.get(
                "special_token_names",
                ["cls"] + [f"register_{index}" for index in range(self.special_count - 1)],
            )
        )
        self._validate()

    def _validate(self) -> None:
        validate_manifest_compatibility(
            self.manifest_path,
            self.records,
            self.token_metadata,
            "tokens espaciales",
            self.source_manifest_path,
        )
        validate_manifest_compatibility(
            self.manifest_path,
            self.records,
            self.special_metadata,
            "tokens especiales",
            self.source_manifest_path,
        )

        expected_token_shape = tuple(self.token_metadata.get("token_shape", []))
        if expected_token_shape and tuple(self.tokens.shape) != expected_token_shape:
            raise ValueError(
                f"Shape de tokens inesperado: {self.tokens.shape} != {expected_token_shape}"
            )
        expected_special_shape = tuple(
            self.special_metadata.get("special_token_shape", [])
        )
        if expected_special_shape and tuple(self.special_tokens.shape) != expected_special_shape:
            raise ValueError(
                "Shape de tokens especiales inesperado: "
                f"{self.special_tokens.shape} != {expected_special_shape}"
            )
        if self.tokens.ndim != 3 or self.special_tokens.ndim != 3:
            raise ValueError(
                "Se esperaban spatial [N,T,D] y special [N,S,D], se obtuvo "
                f"{self.tokens.shape} y {self.special_tokens.shape}"
            )
        if len(self.records) != self.tokens.shape[0] or len(self.records) != self.special_tokens.shape[0]:
            raise ValueError(
                "Filas inconsistentes: "
                f"manifest={len(self.records)} spatial={self.tokens.shape[0]} "
                f"special={self.special_tokens.shape[0]}"
            )
        if self.special_tokens.shape[2] != self.token_dim:
            raise ValueError(
                f"Dimensiones incompatibles: spatial={self.token_dim} "
                f"special={self.special_tokens.shape[2]}"
            )
        if self.token_grid[0] * self.token_grid[1] != self.token_count:
            raise ValueError(
                f"Grid {self.token_grid} incompatible con {self.token_count} tokens"
            )
        if self.targets.shape != (len(self.records), self.num_classes):
            raise ValueError(f"Shape de targets inesperado: {self.targets.shape}")
        if not np.allclose(self.targets.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Los targets no suman 1")
        if len(self.special_token_names) != self.special_count:
            raise ValueError(
                f"Nombres especiales incompatibles: {len(self.special_token_names)} "
                f"!= {self.special_count}"
            )
        token_weights = self.token_metadata.get("model_weights_sha256")
        special_weights = self.special_metadata.get("model_weights_sha256")
        if token_weights and special_weights and token_weights != special_weights:
            raise ValueError(
                "Spatial y special tokens provienen de pesos DINOv3 distintos"
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        spatial_tokens = torch.from_numpy(np.array(self.tokens[index], copy=True))
        special_tokens = torch.from_numpy(
            np.array(self.special_tokens[index], copy=True)
        )
        target = torch.from_numpy(self.targets[index])
        return spatial_tokens, special_tokens, target, index

    def split_indices(
        self,
        validation_regions: Sequence[str],
        test_regions: Sequence[str],
    ) -> Tuple[List[int], List[int], List[int]]:
        validation = set(validation_regions)
        test = set(test_regions)
        overlap = validation & test
        if overlap:
            raise ValueError(f"Regiones repetidas en validation y test: {sorted(overlap)}")
        known = {record["region"] for record in self.records}
        unknown = (validation | test) - known
        if unknown:
            raise ValueError(f"Regiones desconocidas en split: {sorted(unknown)}")

        train_indices: List[int] = []
        validation_indices: List[int] = []
        test_indices: List[int] = []
        for index, record in enumerate(self.records):
            region = record["region"]
            if region in validation:
                validation_indices.append(index)
            elif region in test:
                test_indices.append(index)
            else:
                train_indices.append(index)
        if not train_indices or not validation_indices or not test_indices:
            raise ValueError(
                "El split debe contener train, validation y test no vacios: "
                f"{len(train_indices)}, {len(validation_indices)}, {len(test_indices)}"
            )
        return train_indices, validation_indices, test_indices

    def region_counts(self, indices: Sequence[int]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for index in indices:
            region = self.records[index]["region"]
            counts[region] = counts.get(region, 0) + 1
        return dict(sorted(counts.items()))


class E2CachedTokenGlobalDataset(E2CachedTokenDataset):
    """Return aligned spatial tokens and one global DINOv3 descriptor."""

    def __init__(
        self,
        manifest_path: Path,
        token_dir: Path,
        global_feature_dir: Path,
    ):
        super().__init__(manifest_path, token_dir)
        self.global_feature_dir = Path(global_feature_dir).expanduser().resolve()
        self.global_metadata_path = self.global_feature_dir / "metadata.json"
        for path in (
            self.global_feature_dir / "features.npy",
            self.global_metadata_path,
        ):
            if not path.exists():
                raise FileNotFoundError(path)

        self.global_metadata = json.loads(
            self.global_metadata_path.read_text(encoding="utf-8")
        )
        self.global_features = np.load(
            self.global_feature_dir / "features.npy",
            mmap_mode="r",
        )
        self.global_dim = int(self.global_features.shape[1])
        self._validate_global_features()

    def _validate_global_features(self) -> None:
        expected_hash = self.global_metadata.get("manifest_sha256")
        actual_hash = sha256_file(self.manifest_path)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(
                "Los features globales no corresponden al manifest: "
                f"{expected_hash} != {actual_hash}"
            )
        expected_shape = tuple(self.global_metadata.get("feature_shape", []))
        if expected_shape and tuple(self.global_features.shape) != expected_shape:
            raise ValueError(
                "Shape de features globales inesperado: "
                f"{self.global_features.shape} != {expected_shape}"
            )
        if self.global_features.shape[0] != len(self.records):
            raise ValueError(
                "Tokens y features globales tienen distinto numero de filas: "
                f"{len(self.records)} != {self.global_features.shape[0]}"
            )
        global_classes = self.global_metadata.get("class_names")
        if global_classes and list(global_classes) != self.class_names:
            raise ValueError(
                "Clases incompatibles en features globales: "
                f"{global_classes} != {self.class_names}"
            )
        token_weights = self.metadata.get("model_weights_sha256")
        global_weights = self.global_metadata.get("model_weights_sha256")
        if token_weights and global_weights and token_weights != global_weights:
            raise ValueError(
                "Tokens y features globales provienen de pesos DINOv3 distintos"
            )
        if self.global_features.ndim != 2:
            raise ValueError(
                "Se esperaban features globales [N,D], se obtuvo "
                f"{self.global_features.shape}"
            )
        if not np.isfinite(self.global_features).all():
            raise ValueError("Los features globales contienen NaN o infinito")

    def __getitem__(self, index: int):
        tokens = torch.from_numpy(np.array(self.tokens[index], copy=True))
        global_features = torch.from_numpy(
            np.array(self.global_features[index], copy=True)
        )
        target = torch.from_numpy(self.targets[index])
        return tokens, global_features, target, index
