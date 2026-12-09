import numpy as np
import pandas as pd
from config import SOIL_FEATURES, SOIL_LABEL

# Table 2 thresholds and Eq. (33)-(35) in the supplied manuscript.
THRESHOLDS = {
    "N_kg_ha": 280.0, "P_kg_ha": 11.0, "K_kg_ha": 118.0,
    "OC_percent": 0.50, "S_mg_kg": 10.0, "Zn_mg_kg": 0.60,
    "Fe_mg_kg": 4.50, "Cu_mg_kg": 0.20, "Mn_mg_kg": 2.00,
    "B_mg_kg": 0.50
}
NUTRIENTS = list(THRESHOLDS)

def generate_rule_labels(df):
    """Fertile=1 iff >=7/10 nutrients meet thresholds, 6.5<=pH<=7.5, EC<2."""
    missing = [c for c in SOIL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing soil columns: {missing}")
    sufficient = pd.DataFrame({
        col: pd.to_numeric(df[col], errors="coerce") >= threshold
        for col, threshold in THRESHOLDS.items()
    })
    score = sufficient.sum(axis=1)
    valid = (
        (score >= 7) &
        (pd.to_numeric(df["pH"], errors="coerce").between(6.5, 7.5)) &
        (pd.to_numeric(df["EC_dS_m"], errors="coerce") < 2.0)
    )
    return valid.astype("int64")

def compare_existing_labels(df):
    if SOIL_LABEL not in df.columns:
        raise ValueError(f"CSV must contain {SOIL_LABEL!r}")
    given = pd.to_numeric(df[SOIL_LABEL], errors="coerce")
    if given.isna().any():
        raise ValueError("Fertility_Label contains missing/non-numeric values.")
    rule = generate_rule_labels(df)
    return pd.DataFrame({
        "CSV_label": given.astype(int),
        "Rule_label": rule,
        "Match": given.astype(int).eq(rule)
    })
