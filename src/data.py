from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ID_COLUMNS = ["image_name", "Patient", "patient_id", "filename", "file_name", "eid"]
CHADSVAS_COLUMNS = ["CHADSVAS", "chadsvas_score", "chadsvas", "CHA2DS2_VASc"]
LABEL_COLUMNS = ["gt_I48", "AF_GroundTruth", "atrial_fibrillation", "AF", "I48", "label"]
CLINICAL_ALIASES = {
    "age": ["Age", "age", "Age (years) "],
    "gender": ["Gender", "gender", "Sex", "sex"],
    "female": ["Female", "female"],
    "hf": ["HF", "heart_failure", "Heart Failure ", "Heart Failure"],
    "hypertension": ["Hypertension", "hypertension"],
    "prior_cva": ["Prior CVA/TIA/TE", "prior_cva", "Prior CVA"],
    "diabetes": ["Diabetes", "diabetes"],
    "pad": [
        "Peripheral arterial disease",
        "peripheral_arterial_disease",
        "Peripheral Artey Disease \n",
        "Peripheral Artey Disease",
    ],
}


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    return next((column for column in candidates if column in columns), None)


def collect_images(input_dir: Path) -> List[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def infer_label_from_path(path: Path) -> Optional[int]:
    for parent in path.parents:
        name = parent.name.lower()
        if name in {"class_0", "0", "control", "controls", "no_af", "negative"}:
            return 0
        if name in {"class_1", "1", "case", "cases", "af", "positive"}:
            return 1
    return None


def build_transform(split: str, input_size: int):
    if split == "train":
        return create_transform(
            input_size=input_size,
            is_training=True,
            color_jitter=None,
            auto_augment="rand-m9-mstd0.5-inc1",
            interpolation=transforms.InterpolationMode.BICUBIC,
            re_prob=0.25,
            re_mode="pixel",
            re_count=1,
            mean=IMAGENET_DEFAULT_MEAN,
            std=IMAGENET_DEFAULT_STD,
        )

    crop_pct = 224 / 256 if input_size <= 224 else 1.0
    size = int(input_size / crop_pct)
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )


def coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def binary_series(df: pd.DataFrame, column: Optional[str]) -> pd.Series:
    if column is None:
        return pd.Series(0.0, index=df.index)
    return (coerce_numeric(df[column]).fillna(0) > 0).astype(float)


def female_indicator(df: pd.DataFrame, female_code: str = "auto") -> pd.Series:
    columns = list(df.columns)
    female_column = first_existing(columns, CLINICAL_ALIASES["female"])
    if female_column is not None:
        return (coerce_numeric(df[female_column]) == 1).astype(float).fillna(0)

    gender_column = first_existing(columns, CLINICAL_ALIASES["gender"])
    if gender_column is None:
        return pd.Series(0.0, index=df.index)

    code = 0 if female_code == "auto" else int(female_code)
    return (coerce_numeric(df[gender_column]) == code).astype(float).fillna(0)


def calculate_chadsvas(df: pd.DataFrame, female_code: str = "auto") -> pd.Series:
    columns = list(df.columns)
    age_column = first_existing(columns, CLINICAL_ALIASES["age"])
    if age_column is None:
        raise ValueError("Cannot calculate CHADSVAS because no age column was found.")

    age = coerce_numeric(df[age_column])
    age_mean = float(age.mean()) if age.notna().any() else 0.0
    age = age.fillna(round(age_mean, 1))
    score = (
        binary_series(df, first_existing(columns, CLINICAL_ALIASES["hf"]))
        + binary_series(df, first_existing(columns, CLINICAL_ALIASES["hypertension"]))
        + binary_series(df, first_existing(columns, CLINICAL_ALIASES["prior_cva"])) * 2
        + binary_series(df, first_existing(columns, CLINICAL_ALIASES["diabetes"]))
        + binary_series(df, first_existing(columns, CLINICAL_ALIASES["pad"]))
        + female_indicator(df, female_code)
    )
    score = score + (age >= 75).astype(float) * 2
    score = score + ((age >= 65) & (age < 75)).astype(float)
    return score.astype(float)


def read_clinical_table(
    csv_path: Path,
    image_names: Iterable[str],
    chadsvas_source: str = "auto",
    female_code: str = "auto",
) -> Tuple[Dict[str, float], Dict[str, int]]:
    df = pd.read_csv(csv_path)
    columns = list(df.columns)
    id_column = first_existing(columns, ID_COLUMNS)
    if id_column is None:
        raise ValueError(f"{csv_path} must contain one of these id columns: {ID_COLUMNS}")

    score_column = first_existing(columns, CHADSVAS_COLUMNS)
    if chadsvas_source == "column" and score_column is None:
        raise ValueError(f"{csv_path} does not contain a supported CHADSVAS column.")

    if chadsvas_source in {"auto", "column"} and score_column is not None:
        score_values = coerce_numeric(df[score_column])
    else:
        score_values = calculate_chadsvas(df, female_code=female_code)

    label_column = first_existing(columns, LABEL_COLUMNS)
    image_name_set = set(image_names)
    feature_map: Dict[str, float] = {}
    label_map: Dict[str, int] = {}
    for idx, row in df.iterrows():
        if pd.isna(row[id_column]):
            continue
        key = Path(str(row[id_column])).name
        if key not in image_name_set:
            continue
        score = score_values.loc[idx]
        if not pd.isna(score):
            feature_map[key] = float(score)
        if label_column is not None and not pd.isna(row[label_column]):
            label_map[key] = int(float(row[label_column]))
    return feature_map, label_map


class RetinaAFDataset(Dataset):
    def __init__(
        self,
        image_root: Path,
        split: str,
        transform,
        feature_map: Optional[Dict[str, float]] = None,
        label_map: Optional[Dict[str, int]] = None,
        require_labels: bool = False,
        require_features: bool = False,
    ) -> None:
        split_root = image_root / split
        self.root = split_root if split_root.is_dir() else image_root
        self.image_paths = collect_images(self.root)
        self.transform = transform
        self.feature_map = feature_map or {}
        self.label_map = label_map or {}
        self.require_features = require_features
        self.require_labels = require_labels
        if not self.image_paths:
            raise FileNotFoundError(f"No images found under {self.root}")
        if require_labels:
            missing = [path.name for path in self.image_paths if self._label_for(path) is None]
            if missing:
                raise ValueError(f"Missing labels for {len(missing)} images, examples: {missing[:5]}")
        if require_features:
            missing = [path.name for path in self.image_paths if path.name not in self.feature_map]
            if missing:
                raise ValueError(f"Missing CHADSVAS for {len(missing)} images, examples: {missing[:5]}")

    def _label_for(self, path: Path) -> Optional[int]:
        label = infer_label_from_path(path)
        if label is None:
            label = self.label_map.get(path.name)
        return label

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        label = self._label_for(path)
        if label is None:
            label = -1
        feature = self.feature_map.get(path.name, 0.0)
        return image, torch.tensor(label, dtype=torch.long), torch.tensor(feature, dtype=torch.float32), str(path)

