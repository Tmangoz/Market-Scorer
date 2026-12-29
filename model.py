import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "median_income",
    "median_gross_rent",
    "vacancy_rate_pct",
    "owner_occ_pct",
    "dist_to_clay_miles",
]

FEATURE_LABELS = {
    "median_income": "income",
    "median_gross_rent": "rent level",
    "vacancy_rate_pct": "vacancy",
    "owner_occ_pct": "owner occupancy",
    "dist_to_clay_miles": "proximity to Clay",
}


def run_sleeper_model(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Fit a regularized Ridge regression predicting log(median_home_value)
    from local fundamentals to identify undervalued 'sleeper' ZIP codes.
    """
    work = df.dropna(subset=FEATURE_COLS + ["median_home_value"]).copy()
    if len(work) < 6:
        raise ValueError("Need at least 6 complete ZIP codes to fit the Ridge model.")

    X = work[FEATURE_COLS].values
    y_log = np.log(work["median_home_value"].values)

    alphas = np.logspace(-2, 3, 25)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=alphas)),
    ])
    pipe.fit(X, y_log)

    y_pred_log = pipe.predict(X)
    work["predicted_fair_value"] = np.exp(y_pred_log).round(0)
    work["residual_dollars"] = (work["median_home_value"] - work["predicted_fair_value"]).round(0)
    work["residual_pct"] = (
        (work["median_home_value"] - work["predicted_fair_value"])
        / work["predicted_fair_value"]
        * 100.0
    ).round(1)

    def classify(pct: float) -> str:
        if pct <= -5.0:
            return "Sleeper (Undervalued)"
        if pct >= 5.0:
            return "Overheated / Pullback Risk"
        return "Fair Value"

    work["market_signal"] = work["residual_pct"].apply(classify)

    # Extract standardized feature contributions for plain-English explanations
    scaler: StandardScaler = pipe.named_steps["scaler"]
    ridge: RidgeCV = pipe.named_steps["ridge"]
    X_scaled = scaler.transform(X)
    coefs = ridge.coef_

    drivers = []
    for i in range(len(work)):
        contrib = X_scaled[i] * coefs
        top_pos_idx = int(np.argmax(contrib))
        top_neg_idx = int(np.argmin(contrib))
        pos_name = FEATURE_LABELS[FEATURE_COLS[top_pos_idx]]
        neg_name = FEATURE_LABELS[FEATURE_COLS[top_neg_idx]]
        drivers.append(f"Boosted by {pos_name}; dragged by {neg_name}")
    work["key_drivers"] = drivers

    r2 = float(pipe.score(X, y_log))
    meta = {
        "alpha": float(ridge.alpha_),
        "r2_score": round(r2, 3),
        "n_zips": len(work),
        "coefficients": {
            FEATURE_LABELS[col]: round(float(c), 4)
            for col, c in zip(FEATURE_COLS, coefs)
        },
    }

    return work.sort_values("residual_pct", ascending=True).reset_index(drop=True), meta


if __name__ == "__main__":
    raw = pd.read_csv("cny_micron_scores.csv", dtype={"zip_code": str})
    scored, info = run_sleeper_model(raw)
    scored.to_csv("cny_predictions.csv", index=False)
    print(f"RidgeCV alpha={info['alpha']:.3f} | R^2={info['r2_score']} | n={info['n_zips']}")
    print("\nTop Sleeper Candidates:")
    print(
        scored[
            ["zip_code", "town_label", "median_home_value", "predicted_fair_value",
             "residual_pct", "market_signal"]
        ].head(10).to_string(index=False)
    )
