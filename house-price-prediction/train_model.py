"""Train and evaluate house price prediction models on house_cleaned.csv (in INR)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "house_cleaned.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CRORE_TO_INR = 10_000_000.0
MIN_VALID_AREA_SQFT = 200.0
MAX_VALID_AREA_SQFT = 25_000.0


def format_inr(value: float, decimals: int = 0) -> str:
    """Format a numeric amount in Indian Rupees using the Indian numbering system."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if decimals > 0:
        int_part, dec_part = f"{abs_val:.{decimals}f}".split(".")
        suffix = f".{dec_part}"
    else:
        int_part = f"{round(abs_val):.0f}"
        suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        grouped = ",".join(reversed(groups)) + "," + last_three

    return f"{sign}₹{grouped}{suffix}"


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Print dataset shape, columns, dtypes, missing values, and return summary metadata."""
    print("=" * 74)
    print("DATASET INSPECTION")
    print("=" * 74)
    print(f"File : {DATA_PATH.name}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns and Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col:<18} {str(dtype)}")

    missing = df.isnull().sum()
    print("\nMissing Values per Column:")
    for col, count in missing.items():
        print(f"  - {col:<18} {int(count)}")

    dup_count = int(df.duplicated().sum())
    print(f"\nExact Duplicate Rows: {dup_count}")

    area_lt_min = int((df["area"] < MIN_VALID_AREA_SQFT).sum())
    area_gt_max = int((df["area"] > MAX_VALID_AREA_SQFT).sum())
    print(
        f"Area Outliers       : {area_lt_min} rows < {MIN_VALID_AREA_SQFT:.0f} sq.ft., "
        f"{area_gt_max} rows > {MAX_VALID_AREA_SQFT:,.0f} sq.ft."
    )

    return {
        "raw_rows": int(df.shape[0]),
        "raw_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(count) for col, count in missing.items()},
        "duplicate_rows": dup_count,
    }


def detect_target_column(df: pd.DataFrame) -> str:
    """Automatically identify the target price column while ignoring derived ratio columns."""
    lowered = {col.lower(): col for col in df.columns}
    for candidate in ("price", "sale_price", "house_price", "target_price", "target"):
        if candidate in lowered:
            return lowered[candidate]

    price_like = [
        col
        for col in df.columns
        if "price" in col.lower() and "per_sqft" not in col.lower() and "sqft" not in col.lower()
    ]
    if len(price_like) == 1:
        return price_like[0]

    raise ValueError(
        f"Could not unambiguously identify target price column from columns: {list(df.columns)}"
    )


def extract_locality(df: pd.DataFrame) -> pd.Series:
    """Extract clean locality names from property_name, falling back to address."""
    from_name = df["property_name"].astype(str).str.extract(r"in\s+(.+)$")[0].str.strip()
    from_addr = df["address"].fillna("").astype(str).str.split(",").str[0].str.strip()
    locality = from_name.where(from_name.notna() & (from_name != ""), from_addr)
    return locality.replace("", "Unknown").fillna("Unknown")


def clean_dataset(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean duplicates, missing targets/areas, unit-error outliers, and leakage/text columns."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates()
    duplicates_removed = initial_rows - len(cleaned)

    after_dups = len(cleaned)
    cleaned = cleaned.dropna(subset=[target_col, "area"]).copy()
    missing_target_or_area_removed = after_dups - len(cleaned)

    non_positive_mask = (cleaned[target_col] <= 0) | (cleaned["area"] <= 0)
    non_positive_removed = int(non_positive_mask.sum())
    cleaned = cleaned.loc[~non_positive_mask].copy()

    area_outlier_mask = (cleaned["area"] < MIN_VALID_AREA_SQFT) | (
        cleaned["area"] > MAX_VALID_AREA_SQFT
    )
    area_outliers_removed = int(area_outlier_mask.sum())
    cleaned = cleaned.loc[~area_outlier_mask].copy()

    # Convert target price from Crores to exact Indian Rupees (₹)
    cleaned[target_col] = cleaned[target_col].astype(float) * CRORE_TO_INR
    cleaned["locality"] = extract_locality(cleaned)
    cleaned["facing"] = cleaned["facing"].fillna("Not Specified").astype(str).str.strip()
    cleaned["society"] = cleaned["society"].fillna("independent").astype(str).str.strip()
    cleaned["balcony"] = cleaned["balcony"].fillna("0").astype(str).str.strip()
    cleaned["additionalRoom"] = (
        cleaned["additionalRoom"].fillna("not available").astype(str).str.strip()
    )
    cleaned["agePossession"] = (
        cleaned["agePossession"].fillna("undefined").astype(str).str.strip()
    )

    feature_columns = [
        "locality",
        "society",
        "area",
        "bedRoom",
        "bathroom",
        "balcony",
        "additionalRoom",
        "floorNum",
        "facing",
        "agePossession",
    ]

    dropped_columns = {
        "price_per_sqft": "Derived directly from (price * 1e7) / area (target leakage).",
        "property_type": "Constant single value ('house') across all rows.",
        "property_name": "Replaced by extracted 'locality' feature.",
        "areaWithType": "Semi-structured text duplicating numeric 'area'.",
        "address": "High-cardinality street address text; superseded by 'locality'.",
        "nearbyLocations": "High-cardinality list text string.",
        "description": "Free-text listing description.",
        "furnishDetails": "High-cardinality JSON-like furnishing list string.",
        "features": "High-cardinality JSON-like amenity list string.",
        "rating": "High-cardinality nested rating list string.",
    }

    cleaned = cleaned[feature_columns + [target_col]].copy()

    cleaning_summary = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(duplicates_removed),
        "missing_target_or_area_removed": int(missing_target_or_area_removed),
        "non_positive_removed": non_positive_removed,
        "area_outliers_removed": area_outliers_removed,
        "min_valid_area_sqft": MIN_VALID_AREA_SQFT,
        "max_valid_area_sqft": MAX_VALID_AREA_SQFT,
        "price_unit": "INR (converted from Crores using 1 Crore = 10,000,000 INR)",
        "final_rows": int(len(cleaned)),
        "dropped_columns": dropped_columns,
    }

    print("\n" + "=" * 74)
    print("DATA CLEANING SUMMARY")
    print("=" * 74)
    print(f"Initial rows                    : {cleaning_summary['initial_rows']}")
    print(f"Duplicates removed              : {cleaning_summary['duplicates_removed']}")
    print(
        f"Missing price/area removed      : {cleaning_summary['missing_target_or_area_removed']}"
    )
    print(f"Zero/negative price/area removed: {cleaning_summary['non_positive_removed']}")
    print(
        f"Area unit outliers removed      : {cleaning_summary['area_outliers_removed']} "
        f"(kept {MIN_VALID_AREA_SQFT:.0f}–{MAX_VALID_AREA_SQFT:,.0f} sq.ft.)"
    )
    print(f"Clean rows remaining            : {cleaning_summary['final_rows']}")
    print(f"Target unit                     : {cleaning_summary['price_unit']}")
    print("Dropped columns:")
    for col, reason in dropped_columns.items():
        print(f"  - {col}: {reason}")

    return cleaned, cleaning_summary


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for numeric scaling and categorical encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Not Specified")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", min_frequency=3),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def build_feature_metadata(
    X: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
) -> dict[str, Any]:
    """Capture feature ranges, defaults, and categories so the Streamlit UI mirrors training data."""
    metadata: dict[str, Any] = {}

    for col in numeric_features:
        series = X[col].dropna()
        is_integer_like = bool(np.all(np.isclose(series % 1, 0)))
        metadata[col] = {
            "kind": "numeric",
            "is_integer": is_integer_like,
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "unique_count": int(series.nunique()),
            "unique_values": (
                sorted(float(v) for v in series.unique())
                if series.nunique() <= 30
                else None
            ),
        }

    for col in categorical_features:
        series = X[col].dropna().astype(str)
        counts = series.value_counts()
        if col == "balcony":
            order = ["0", "1", "2", "3", "3+"]
            options = [v for v in order if v in set(series)] + sorted(
                v for v in series.unique() if v not in order
            )
        else:
            options = sorted(series.unique().tolist())

        metadata[col] = {
            "kind": "categorical",
            "mode": str(counts.index[0]),
            "options": options,
        }

    return metadata


def train_and_evaluate() -> None:
    """Execute full inspection, cleaning, training, evaluation, and artifact saving."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    inspection = inspect_dataset(raw_df)

    target_col = detect_target_column(raw_df)
    print(f"\nDetected target column: '{target_col}' (converted to INR)")

    clean_df, cleaning_summary = clean_dataset(raw_df, target_col)

    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(
        f"\nTrain/Test split (80/20): {len(X_train)} train rows, {len(X_test)} test rows"
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=5.0, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
    }

    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidate_models.items():
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))

        results.append(
            {
                "model": name,
                "r2": r2,
                "mae": mae,
                "rmse": rmse,
            }
        )
        trained_pipelines[name] = pipeline

    results.sort(key=lambda item: (-item["r2"], item["rmse"]))
    best_result = results[0]
    best_model_name = best_result["model"]
    best_pipeline = trained_pipelines[best_model_name]

    print("\n" + "=" * 78)
    print("MODEL COMPARISON (TEST SET — INDIAN RUPEES)")
    print("=" * 78)
    print(f"{'Model':<30} {'R2':>8} {'MAE (INR)':>18} {'RMSE (INR)':>18}")
    print("-" * 78)
    for row in results:
        marker = " *BEST*" if row["model"] == best_model_name else ""
        print(
            f"{row['model']:<30} {row['r2']:>8.4f} "
            f"{format_inr(row['mae']):>18} {format_inr(row['rmse']):>18}{marker}"
        )
    print("-" * 78)
    print(
        f"Selected best model: {best_model_name} "
        f"(R2={best_result['r2']:.4f}, MAE={format_inr(best_result['mae'])}, "
        f"RMSE={format_inr(best_result['rmse'])})"
    )

    sample_row = X_test.iloc[[0]]
    sample_actual = float(y_test.iloc[0])
    sample_pred = float(best_pipeline.predict(sample_row)[0])
    print(
        f"Sample test prediction ({sample_row['locality'].iloc[0]}, "
        f"{int(sample_row['area'].iloc[0])} sq.ft.): "
        f"Predicted={format_inr(sample_pred)} | Actual={format_inr(sample_actual)}"
    )

    joblib.dump(best_pipeline, MODEL_PATH)

    locality_society_map: dict[str, list[str]] = {}
    grouped = (
        X.assign(locality=X["locality"].astype(str), society=X["society"].astype(str))
        .groupby("locality")["society"]
        .unique()
    )
    locality_society_map = {
        str(loc): sorted(socs.tolist()) for loc, socs in grouped.items()
    }

    locality_median_price = {
        str(loc): float(val)
        for loc, val in clean_df.groupby("locality")[target_col].median().items()
    }

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": DATA_PATH.name,
        "currency": "INR",
        "currency_symbol": "₹",
        "target_column": target_col,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model": best_model_name,
        "selection_criterion": "Highest test R2 score (tie-breaker: lowest RMSE)",
        "models": results,
        "feature_columns": list(X.columns),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_metadata": build_feature_metadata(
            X, numeric_features, categorical_features
        ),
        "locality_society_map": locality_society_map,
        "locality_median_price": locality_median_price,
        "overall_median_price_inr": float(clean_df[target_col].median()),
        "inspection": inspection,
        "cleaning": cleaning_summary,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    print(f"\nSaved best pipeline to: {MODEL_PATH}")
    print(f"Saved evaluation metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
