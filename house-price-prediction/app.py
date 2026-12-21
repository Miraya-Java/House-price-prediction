"""Single-page Streamlit web application for the ML House Price Prediction System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

st.set_page_config(
    page_title="ML House Price Prediction System",
    page_icon=":material/home:",
    layout="wide",
    initial_sidebar_state="expanded",
)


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


def format_inr_short(value: float) -> str:
    """Return a concise Lakh/Crore summary for display alongside exact rupee amounts."""
    if value >= 10_000_000:
        return f"₹{value / 10_000_000:.2f} Cr"
    if value >= 100_000:
        return f"₹{value / 100_000:.2f} Lakh"
    return format_inr(value)


@st.cache_resource
def load_model():
    """Load the persisted Scikit-learn prediction pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict[str, Any]:
    """Load saved training metadata and model evaluation metrics."""
    with open(METRICS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def render_sidebar(metrics: dict[str, Any]) -> None:
    """Render sidebar summary with active model metrics and dataset overview."""
    st.sidebar.header("House Price ML", divider="gray")
    st.sidebar.caption("Scikit-learn regression pipeline (INR)")

    best_name = metrics["best_model"]
    best_row = next(m for m in metrics["models"] if m["model"] == best_name)

    st.sidebar.subheader("Active model")
    st.sidebar.success(f"**{best_name}**")
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Test R²", f"{best_row['r2']:.4f}", border=True, height="stretch")
    col2.metric(
        "MAE",
        format_inr_short(best_row["mae"]),
        border=True,
        height="stretch",
        help=format_inr(best_row["mae"]),
    )
    st.sidebar.metric(
        "RMSE",
        format_inr_short(best_row["rmse"]),
        border=True,
        help=format_inr(best_row["rmse"]),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Dataset summary")
    cleaning = metrics["cleaning"]
    overall_median = float(metrics["overall_median_price_inr"])
    st.sidebar.markdown(
        f"- **Source:** `{metrics['dataset_file']}`\n"
        f"- **Raw rows:** {cleaning['initial_rows']:,}\n"
        f"- **Clean rows:** {cleaning['final_rows']:,}\n"
        f"- **Features used:** {len(metrics['feature_columns'])}\n"
        f"- **Median price:** {format_inr(overall_median)} ({format_inr_short(overall_median)})"
    )

    with st.sidebar.expander("Excluded columns & why"):
        for col, reason in cleaning["dropped_columns"].items():
            st.markdown(f"- **`{col}`**: {reason}")


if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error(
        "Model artifacts (`model.joblib`, `model_metrics.json`) were not found. "
        "Run `py -3.14 train_model.py` first."
    )
    st.stop()

model = load_model()
metrics = load_metrics()

st.title("ML House Price Prediction System")
st.caption(
    "Estimate residential property prices in Indian Rupees (₹) using the trained "
    f"Scikit-learn pipeline (`{metrics['dataset_file']}`)."
)

render_sidebar(metrics)

st.subheader("Predict property value")
st.write(
    "Select the property location and specifications below (matching the cleaned features of "
    f"`{metrics['dataset_file']}`) and click **Predict Price**."
)

meta = metrics["feature_metadata"]
locality_society_map: dict[str, list[str]] = metrics.get("locality_society_map", {})
locality_median_map: dict[str, float] = metrics.get("locality_median_price", {})
overall_median_inr = float(metrics["overall_median_price_inr"])

locality_options = meta["locality"]["options"]
default_locality = meta["locality"]["mode"]
selected_locality = st.selectbox(
    "Locality (`locality`)",
    options=locality_options,
    index=locality_options.index(default_locality)
    if default_locality in locality_options
    else 0,
    key="locality",
    help="Neighborhood or sector extracted from the listing. Societies in this locality are listed first below.",
)

all_societies = meta["society"]["options"]
local_societies = locality_society_map.get(selected_locality, [])
ordered_societies = local_societies + [
    s for s in all_societies if s not in local_societies
]
default_society = (
    "independent"
    if "independent" in ordered_societies
    else (local_societies[0] if local_societies else meta["society"]["mode"])
)

with st.form("prediction_form"):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### Size & layout")
        area = st.number_input(
            "Area in sq. ft. (`area`)",
            min_value=int(meta["area"]["min"]),
            max_value=int(meta["area"]["max"]),
            value=int(round(meta["area"]["median"])),
            step=50,
            key="area",
        )
        bedrooms = st.number_input(
            "Bedrooms (`bedRoom`)",
            min_value=int(meta["bedRoom"]["min"]),
            max_value=int(meta["bedRoom"]["max"]),
            value=int(round(meta["bedRoom"]["median"])),
            step=1,
            key="bedRoom",
        )
        bathrooms = st.number_input(
            "Bathrooms (`bathroom`)",
            min_value=int(meta["bathroom"]["min"]),
            max_value=int(meta["bathroom"]["max"]),
            value=int(round(meta["bathroom"]["median"])),
            step=1,
            key="bathroom",
        )
        floor_num = st.number_input(
            "Number of floors (`floorNum`)",
            min_value=int(meta["floorNum"]["min"]),
            max_value=int(meta["floorNum"]["max"]),
            value=int(round(meta["floorNum"]["median"])),
            step=1,
            key="floorNum",
        )

    with col_b:
        st.markdown("#### Rooms & property age")
        balcony_options = meta["balcony"]["options"]
        default_balcony = meta["balcony"]["mode"]
        balcony = st.selectbox(
            "Balconies (`balcony`)",
            options=balcony_options,
            index=balcony_options.index(default_balcony)
            if default_balcony in balcony_options
            else 0,
            key="balcony",
        )
        add_room_options = meta["additionalRoom"]["options"]
        default_add_room = meta["additionalRoom"]["mode"]
        additional_room = st.selectbox(
            "Additional rooms (`additionalRoom`)",
            options=add_room_options,
            index=add_room_options.index(default_add_room)
            if default_add_room in add_room_options
            else 0,
            key="additionalRoom",
        )
        age_options = meta["agePossession"]["options"]
        default_age = meta["agePossession"]["mode"]
        age_possession = st.selectbox(
            "Property age / possession (`agePossession`)",
            options=age_options,
            index=age_options.index(default_age) if default_age in age_options else 0,
            key="agePossession",
        )

    with col_c:
        st.markdown("#### Society & orientation")
        society = st.selectbox(
            "Society / project (`society`)",
            options=ordered_societies,
            index=ordered_societies.index(default_society)
            if default_society in ordered_societies
            else 0,
            key="society",
            help=f"Societies found in {selected_locality} are prioritized at the top.",
        )
        facing_options = meta["facing"]["options"]
        default_facing = meta["facing"]["mode"]
        facing = st.selectbox(
            "Facing direction (`facing`)",
            options=facing_options,
            index=facing_options.index(default_facing)
            if default_facing in facing_options
            else 0,
            key="facing",
        )

    submitted = st.form_submit_button(
        "Predict Price",
        type="primary",
        icon=":material/calculate:",
        width="stretch",
    )

if submitted:
    input_row = {
        "locality": selected_locality,
        "society": society,
        "area": float(area),
        "bedRoom": int(bedrooms),
        "bathroom": int(bathrooms),
        "balcony": str(balcony),
        "additionalRoom": str(additional_room),
        "floorNum": float(floor_num),
        "facing": str(facing),
        "agePossession": str(age_possession),
    }
    input_df = pd.DataFrame([input_row], columns=metrics["feature_columns"])
    raw_prediction = float(model.predict(input_df)[0])
    predicted_price = max(0.0, raw_prediction)

    locality_median = float(
        locality_median_map.get(selected_locality, overall_median_inr)
    )
    implied_ppsf = predicted_price / max(1.0, float(area))
    pct_vs_locality = (
        ((predicted_price - locality_median) / locality_median) * 100
        if locality_median > 0
        else 0.0
    )

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Estimated Market Price",
        format_inr(predicted_price),
        delta=f"{pct_vs_locality:+.1f}% vs {selected_locality} median ({format_inr_short(predicted_price)})",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Implied Price / Sq. Ft.",
        format_inr(implied_ppsf, decimals=2),
        delta=f"Area: {int(area):,} sq. ft.",
        delta_color="off",
        border=True,
        height="stretch",
    )
    m3.metric(
        f"{selected_locality} Median Price",
        format_inr(locality_median),
        delta=f"Overall median: {format_inr(overall_median_inr)}",
        delta_color="off",
        border=True,
        height="stretch",
    )

    if raw_prediction < 0:
        st.warning(
            "The model produced a negative raw extrapolation for this unusual "
            "feature combination; the displayed estimate has been floored at ₹0."
        )
