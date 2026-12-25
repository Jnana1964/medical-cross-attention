"""PAD-UFES-20: load the table, check it for label leaks, encode it, split by patient."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_NAMES = {
    "ACK": "Actinic keratosis",
    "BCC": "Basal cell carcinoma",
    "MEL": "Melanoma",
    "NEV": "Nevus (mole)",
    "SCC": "Squamous cell carcinoma",
    "SEK": "Seborrheic keratosis",
}
CANCER = ["BCC", "MEL", "SCC"]
CANCER_IDX = [CLASSES.index(c) for c in CANCER]
MEL_IDX = CLASSES.index("MEL")

YES_NO = ("no", "yes")
REGIONS = (
    "ABDOMEN", "ARM", "BACK", "CHEST", "EAR", "FACE", "FOOT",
    "FOREARM", "HAND", "LIP", "NECK", "NOSE", "SCALP", "THIGH",
)
ORIGINS = ("BRAZIL", "GERMANY", "ITALY", "POMERANIA", "OTHER")


@dataclass(frozen=True)
class Field:
    name: str
    question: str
    choices: tuple[str, ...] = ()  # empty means the field is a number

    @property
    def numeric(self) -> bool:
        return not self.choices

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").replace("fitspatrick", "Fitzpatrick type").capitalize()


# Recorded for every lesion, biopsied or not. The main model uses only these.
CORE_FIELDS = [
    Field("age", "How old is the patient, in years?"),
    Field("region", "Where on the body is the lesion?", REGIONS),
    Field("itch", "Does the lesion itch?", YES_NO),
    Field("grew", "Has the lesion grown recently?", YES_NO),
    Field("hurt", "Does the lesion hurt?", YES_NO),
    Field("changed", "Has the lesion changed in colour or shape recently?", YES_NO),
    Field("bleed", "Has the lesion bled?", YES_NO),
    Field("elevation", "Is the lesion raised above the skin?", YES_NO),
]

# Blank for 804 lesions, every one of them benign. A blank here gives the label away.
LEAKY_FIELDS = [
    Field("smoke", "Does the patient smoke?", YES_NO),
    Field("drink", "Does the patient drink alcohol?", YES_NO),
    Field("background_father", "Where does the father's family come from?", ORIGINS),
    Field("background_mother", "Where does the mother's family come from?", ORIGINS),
    Field("pesticide", "Has the patient worked with pesticides?", YES_NO),
    Field("gender", "What is the patient's gender?", ("FEMALE", "MALE")),
    Field("skin_cancer_history", "Has the patient or family had skin cancer?", YES_NO),
    Field("cancer_history", "Has the patient or family had any cancer?", YES_NO),
    Field("has_piped_water", "Does the home have piped water?", YES_NO),
    Field("has_sewage_system", "Does the home have a sewage system?", YES_NO),
    Field("fitspatrick", "What is the Fitzpatrick skin type?", ("1", "2", "3", "4", "5", "6")),
    Field("diameter_1", "What is the horizontal diameter in mm?"),
    Field("diameter_2", "What is the vertical diameter in mm?"),
]
FIELD_SETS = {"core": CORE_FIELDS, "full": CORE_FIELDS + LEAKY_FIELDS}


# ---------------------------------------------------------------- table
def load_table(path: str | Path) -> pd.DataFrame:
    """Read metadata.csv. Blank and "UNK" both become NaN; true/false become yes/no."""
    df = pd.read_csv(path, dtype=str, keep_default_na=True).replace({"UNK": np.nan})
    unknown = set(df["diagnostic"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unexpected diagnoses in the table: {sorted(unknown)}")
    if df["img_id"].duplicated().any():
        raise ValueError("The table lists the same image twice.")
    for f in CORE_FIELDS + LEAKY_FIELDS:
        col = df[f.name]
        if f.choices == YES_NO:
            df[f.name] = col.str.lower().map({"true": "yes", "false": "no"})
        elif f.numeric:
            df[f.name] = pd.to_numeric(col)
        elif f.choices == ORIGINS:
            col = col.replace({"BRASIL": "BRAZIL"})
            df[f.name] = col.where(col.isna() | col.isin(ORIGINS), "OTHER")
        elif f.name == "fitspatrick":
            df[f.name] = col.str.replace(".0", "", regex=False)
        bad = set() if f.numeric else set(df[f.name].dropna()) - set(f.choices)
        if bad:
            raise ValueError(f"Unexpected values in {f.name}: {sorted(bad)}")
    # A diameter of 0 mm is not a measurement.
    for name in ("diameter_1", "diameter_2"):
        df[name] = df[name].where(df[name] > 0)
    df["label"] = df["diagnostic"].map(CLASSES.index)
    return df.reset_index(drop=True)


def audit(df: pd.DataFrame, seed: int = 0) -> dict:
    """Can the pattern of blanks alone tell cancer from benign? 0.5 means no."""
    cancer = df["diagnostic"].isin(CANCER).astype(int)
    result = {
        "images": len(df),
        "lesions": int(df["lesion_id"].nunique()),
        "patients": int(df["patient_id"].nunique()),
        "class_counts": {c: int((df["diagnostic"] == c).sum()) for c in CLASSES},
    }
    for name, fields in {"core": CORE_FIELDS, "leaky": LEAKY_FIELDS, "full": FIELD_SETS["full"]}.items():
        blank = df[[f.name for f in fields]].isna().astype(int)
        forest = RandomForestClassifier(200, random_state=seed, n_jobs=-1)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        score = cross_val_predict(
            forest, blank, cancer, groups=df["patient_id"], cv=cv, method="predict_proba"
        )[:, 1]
        result[f"blank_pattern_auroc_{name}"] = round(float(roc_auc_score(cancer, score)), 3)
    all_blank = df[[f.name for f in LEAKY_FIELDS]].isna().all(axis=1)
    result["lesions_with_all_13_blank"] = int(all_blank.sum())
    result["cancers_among_them"] = int(cancer[all_blank].sum())
    return result


def make_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[dict[str, np.ndarray]]:
    """Patient-level folds: 80% development (split again into train and validation), 20% test."""
    y, groups = df["label"].to_numpy(), df["patient_id"].to_numpy()
    outer = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    folds = []
    for dev, test in outer.split(df, y, groups):
        inner = StratifiedGroupKFold(6, shuffle=True, random_state=seed)
        tr, va = next(inner.split(dev, y[dev], groups[dev]))
        fold = {"train": dev[tr], "val": dev[va], "test": test}
        sets = [set(groups[i]) for i in fold.values()]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise AssertionError("A patient appears in more than one split.")
        folds.append(fold)
    return folds


# ---------------------------------------------------------------- clinical encoding
@dataclass
class Schema:
    """Turns answers into numbers. Number fields are scaled with training patients only."""

    field_set: str = "core"
    stats: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def fields(self) -> list[Field]:
        return FIELD_SETS[self.field_set]

    def fit(self, df: pd.DataFrame) -> "Schema":
        for f in self.fields:
            if f.numeric:
                self.stats[f.name] = (float(df[f.name].mean()), float(df[f.name].std()) or 1.0)
        return self

    def encode_value(self, f: Field, value) -> float:
        if f.numeric:
            mean, std = self.stats[f.name]
            return (float(value) - mean) / std
        return float(f.choices.index(value))

    def encode(self, rows: pd.DataFrame | list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Return (values, blank), both shaped cases x fields."""
        rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows
        x = np.zeros((len(rows), len(self.fields)), np.float32)
        blank = np.zeros_like(x, dtype=bool)
        for i, row in enumerate(rows):
            for j, f in enumerate(self.fields):
                value = row.get(f.name)
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    blank[i, j] = True
                else:
                    x[i, j] = self.encode_value(f, value)
        return x, blank


def fill_blanks(x: np.ndarray, blank: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace natural blanks with a random known value of the same field.

    "Don't know" was only ever recorded for biopsied lesions, so a blank hints at the label.
    After this, the model meets a blank in training only when modality dropout makes one at random.
    """
    x = x.copy()
    for j in range(x.shape[1]):
        holes = np.flatnonzero(blank[:, j])
        known = x[~blank[:, j], j]
        if len(holes):
            x[holes, j] = rng.choice(known, len(holes))
    return x


def modality_dropout(blank: torch.Tensor, keep_all: float = 0.3) -> torch.Tensor:
    """Hide a random share of fields per case; `keep_all` of the cases stay complete."""
    n = len(blank)
    rate = torch.rand(n, 1, device=blank.device) * (torch.rand(n, 1, device=blank.device) > keep_all)
    return blank | (torch.rand(blank.shape, device=blank.device) < rate)


# ---------------------------------------------------------------- images
def index_images(root: str | Path) -> dict[str, Path]:
    """Map file name to path; the dataset ships its images in several sub-folders."""
    found = {p.name: p for p in Path(root).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    if not found:
        raise FileNotFoundError(f"No images under {root}")
    return found


def open_image(source) -> Image.Image:
    """Open a photo upright and in RGB."""
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")
