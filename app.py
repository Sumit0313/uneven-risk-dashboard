from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


APP_TITLE = "The Risk That Emerged Unevenly"
DATA_DIR = Path("data/raw")
TARGET = "FloodProbability"
ID_COL = "id"
RANDOM_STATE = 42

FEATURE_CATEGORIES = {
    "Climate & exposure": [
        "MonsoonIntensity",
        "ClimateChange",
        "CoastalVulnerability",
        "Landslides",
        "TopographyDrainage",
    ],
    "Land use pressure": [
        "Deforestation",
        "Urbanization",
        "WetlandLoss",
        "AgriculturalPractices",
        "Encroachments",
    ],
    "Infrastructure": [
        "DrainageSystems",
        "DamsQuality",
        "RiverManagement",
        "DeterioratingInfrastructure",
        "Siltation",
    ],
    "Governance & readiness": [
        "IneffectiveDisasterPreparedness",
        "InadequatePlanning",
        "PoliticalFactors",
        "Watersheds",
        "PopulationScore",
    ],
}

STRATEGIES = {
    "Drainage and stormwater upgrade": ["DrainageSystems", "TopographyDrainage", "Siltation"],
    "Wetland and watershed restoration": ["WetlandLoss", "Watersheds", "Deforestation"],
    "Community preparedness program": [
        "IneffectiveDisasterPreparedness",
        "InadequatePlanning",
        "PoliticalFactors",
    ],
    "Coastal and landslide protection": ["CoastalVulnerability", "Landslides", "DamsQuality"],
    "Managed urban growth": ["Urbanization", "Encroachments", "PopulationScore"],
}


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="~",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 3rem;}
        .metric-card {
            border: 1px solid rgba(49, 51, 63, 0.14);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            background: linear-gradient(180deg, rgba(250,252,255,0.98), rgba(244,248,251,0.98));
            min-height: 116px;
        }
        .metric-card .label {
            color: #52616b;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0;
        }
        .metric-card .value {
            color: #102a43;
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.1;
            margin-top: 0.3rem;
        }
        .metric-card .caption {
            color: #627d98;
            font-size: 0.86rem;
            margin-top: 0.45rem;
        }
        .risk-high {color: #b42318; font-weight: 800;}
        .risk-med {color: #b54708; font-weight: 800;}
        .risk-low {color: #067647; font-weight: 800;}
        .small-note {color: #627d98; font-size: 0.9rem;}
        div[data-testid="stSidebar"] {background: #f8fafc;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data() -> Tuple[pd.DataFrame, str]:
    train_path = DATA_DIR / "train.csv"
    flood_path = DATA_DIR / "flood.csv"

    if train_path.exists():
        df = pd.read_csv(train_path)
        source = str(train_path)
    elif flood_path.exists():
        df = pd.read_csv(flood_path)
        source = str(flood_path)
    else:
        raise FileNotFoundError("No train.csv or flood.csv found in data/raw/.")

    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}' was not found.")

    return df, source


def base_features(df: pd.DataFrame) -> List[str]:
    return [
        col
        for col in df.columns
        if col not in {TARGET, ID_COL} and pd.api.types.is_numeric_dtype(df[col])
    ]


def add_engineered_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df.copy()

    for category, cols in FEATURE_CATEGORIES.items():
        present = [c for c in cols if c in out.columns]
        if present:
            safe_name = category.lower().replace(" & ", "_").replace(" ", "_")
            out[f"{safe_name}_index"] = out[present].mean(axis=1)

    exposure = [c for c in ["MonsoonIntensity", "ClimateChange", "CoastalVulnerability"] if c in out]
    capacity = [c for c in ["DrainageSystems", "RiverManagement", "DamsQuality"] if c in out]
    land = [c for c in ["Deforestation", "Urbanization", "WetlandLoss"] if c in out]
    governance = [
        c
        for c in ["IneffectiveDisasterPreparedness", "InadequatePlanning", "PoliticalFactors"]
        if c in out
    ]

    if exposure and capacity:
        out["exposure_capacity_gap"] = out[exposure].mean(axis=1) - out[capacity].mean(axis=1)
    if land and governance:
        out["compound_pressure_index"] = out[land + governance].mean(axis=1)
    if "PopulationScore" in out and exposure:
        out["people_exposure_load"] = out["PopulationScore"] * out[exposure].mean(axis=1)

    return out


@st.cache_resource(show_spinner="Training risk model and explainability artifacts...")
def train_model(sample_size: int = 140_000) -> Dict:
    df, source = load_data()
    features = base_features(df)
    model_df = add_engineered_features(df, features)
    model_features = [c for c in model_df.columns if c not in {TARGET, ID_COL}]

    if len(model_df) > sample_size:
        model_df = model_df.sample(sample_size, random_state=RANDOM_STATE)

    X = model_df[model_features]
    y = model_df[TARGET]
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    if HAS_XGBOOST:
        model = XGBRegressor(
            n_estimators=420,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.86,
            colsample_bytree=0.86,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model_name = "XGBoost Regressor"
    else:
        model = HistGradientBoostingRegressor(
            max_iter=260,
            learning_rate=0.055,
            l2_regularization=0.04,
            random_state=RANDOM_STATE,
        )
        model_name = "HistGradientBoosting Regressor"

    model.fit(X_train, y_train)
    valid_pred = np.clip(model.predict(X_valid), 0, 1)

    correlations = df[features + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    direction = {feature: float(np.sign(correlations.get(feature, 1.0)) or 1.0) for feature in features}

    try:
        if hasattr(model, "feature_importances_"):
            importance_values = model.feature_importances_
        else:
            perm = permutation_importance(
                model,
                X_valid.sample(min(4_000, len(X_valid)), random_state=RANDOM_STATE),
                y_valid.sample(min(4_000, len(y_valid)), random_state=RANDOM_STATE),
                n_repeats=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            importance_values = perm.importances_mean
    except Exception:
        importance_values = np.ones(len(model_features))

    importances = (
        pd.DataFrame({"feature": model_features, "importance": importance_values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "df": df,
        "source": source,
        "features": features,
        "model_features": model_features,
        "model": model,
        "model_name": model_name,
        "metrics": {
            "MAE": float(mean_absolute_error(y_valid, valid_pred)),
            "R2": float(r2_score(y_valid, valid_pred)),
            "Validation rows": int(len(X_valid)),
            "Training rows": int(len(X_train)),
        },
        "importances": importances,
        "direction": direction,
        "regional_mean": float(df[TARGET].mean()),
        "target_quantiles": df[TARGET].quantile([0.25, 0.5, 0.75, 0.9]).to_dict(),
    }


@st.cache_data(show_spinner="Building community risk atlas...")
def build_atlas(max_points: int = 18_000) -> pd.DataFrame:
    artifacts = train_model()
    df = artifacts["df"]
    features = artifacts["features"]
    model_features = artifacts["model_features"]
    model = artifacts["model"]

    atlas = df.sample(min(max_points, len(df)), random_state=RANDOM_STATE).copy()
    model_ready = add_engineered_features(atlas, features)
    atlas["predicted_risk"] = np.clip(model.predict(model_ready[model_features]), 0, 1)
    atlas["risk_gap"] = atlas["predicted_risk"] - artifacts["regional_mean"]

    pca_input = atlas[features].copy()
    scaled = MinMaxScaler().fit_transform(pca_input)
    components = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(scaled)
    component_scaled = MinMaxScaler().fit_transform(components)

    # Demonstration geography: a deterministic regional atlas centered on a flood-prone delta.
    atlas["lat"] = 22.2 + component_scaled[:, 1] * 5.6
    atlas["lon"] = 87.1 + component_scaled[:, 0] * 6.9

    clusters = KMeans(n_clusters=6, n_init=10, random_state=RANDOM_STATE).fit_predict(scaled)
    atlas["cluster"] = clusters.astype(str)
    atlas["risk_band"] = pd.cut(
        atlas["predicted_risk"],
        bins=[0, 0.45, 0.55, 0.65, 1],
        labels=["Low", "Elevated", "High", "Severe"],
        include_lowest=True,
    )
    atlas["hotspot"] = atlas["risk_gap"] > atlas["risk_gap"].quantile(0.9)
    atlas["community_id"] = np.arange(len(atlas)) + 1
    return atlas


def make_feature_payload(values: Dict[str, float], artifacts: Dict) -> pd.DataFrame:
    row = pd.DataFrame([values])
    row = add_engineered_features(row, artifacts["features"])
    for feature in artifacts["model_features"]:
        if feature not in row:
            row[feature] = 0
    return row[artifacts["model_features"]]


def predict_payload(values: Dict[str, float], artifacts: Dict) -> float:
    X = make_feature_payload(values, artifacts)
    return float(np.clip(artifacts["model"].predict(X)[0], 0, 1))


def classify_risk(score: float) -> Tuple[str, str]:
    if score >= 0.65:
        return "Severe", "risk-high"
    if score >= 0.55:
        return "High", "risk-high"
    if score >= 0.45:
        return "Elevated", "risk-med"
    return "Low", "risk-low"


def metric_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def default_profile(artifacts: Dict) -> Dict[str, float]:
    df = artifacts["df"]
    return {feature: float(df[feature].median()) for feature in artifacts["features"]}


def profile_form(artifacts: Dict, key_prefix: str) -> Dict[str, float]:
    values = {}
    features = artifacts["features"]
    df = artifacts["df"]

    for category, cols in FEATURE_CATEGORIES.items():
        present = [c for c in cols if c in features]
        if not present:
            continue
        with st.expander(category, expanded=category in {"Climate & exposure", "Infrastructure"}):
            for col in present:
                max_value = int(max(df[col].max(), 10))
                values[col] = st.slider(
                    col,
                    min_value=0,
                    max_value=max_value,
                    value=int(df[col].median()),
                    step=1,
                    key=f"{key_prefix}_{col}",
                )

    for feature in features:
        values.setdefault(feature, float(df[feature].median()))
    return values


def top_explanations(values: Dict[str, float], artifacts: Dict, limit: int = 8) -> pd.DataFrame:
    X = make_feature_payload(values, artifacts)
    model = artifacts["model"]

    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            contributions = np.asarray(shap_values).reshape(-1)
            return (
                pd.DataFrame({"feature": X.columns, "contribution": contributions})
                .assign(abs_contribution=lambda d: d["contribution"].abs())
                .sort_values("abs_contribution", ascending=False)
                .head(limit)
            )
        except Exception:
            pass

    baseline = artifacts["df"][artifacts["features"]].median().to_dict()
    rows = []
    current_score = predict_payload(values, artifacts)
    for feature in artifacts["features"]:
        counterfactual = values.copy()
        counterfactual[feature] = baseline[feature]
        contribution = current_score - predict_payload(counterfactual, artifacts)
        rows.append({"feature": feature, "contribution": contribution})

    return (
        pd.DataFrame(rows)
        .assign(abs_contribution=lambda d: d["contribution"].abs())
        .sort_values("abs_contribution", ascending=False)
        .head(limit)
    )


def apply_strategy(
    values: Dict[str, float], artifacts: Dict, selected: List[str], intensity: int
) -> Dict[str, float]:
    updated = values.copy()
    df = artifacts["df"]
    direction = artifacts["direction"]
    step = max(1, int(round(intensity / 20)))

    for strategy in selected:
        for feature in STRATEGIES[strategy]:
            if feature not in updated:
                continue
            risk_direction = direction.get(feature, 1.0)
            if risk_direction >= 0:
                updated[feature] = max(float(df[feature].min()), updated[feature] - step)
            else:
                updated[feature] = min(float(df[feature].max()), updated[feature] + step)
    return updated


def page_overview(artifacts: Dict) -> None:
    df = artifacts["df"]
    q = artifacts["target_quantiles"]
    st.title(APP_TITLE)
    st.caption("AI + geospatial explainability dashboard for unequal flood vulnerability.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Communities analyzed", f"{len(df):,}", "Rows loaded from Kaggle data")
    with c2:
        metric_card("Regional average risk", f"{artifacts['regional_mean']:.3f}", "Mean flood probability")
    with c3:
        metric_card("High-risk threshold", f"{q[0.75]:.3f}", "75th percentile vulnerability")
    with c4:
        metric_card("Model", artifacts["model_name"], f"MAE {artifacts['metrics']['MAE']:.4f}")

    st.info(
        "Dataset analysis: the provided files contain numeric flood-risk factors and target probability, "
        "but no real latitude, longitude, region, or geometry columns. The map page therefore uses a "
        "transparent PCA-based community atlas projection so local clusters and hotspots can be demonstrated."
    )

    left, right = st.columns([1.15, 0.85])
    with left:
        hist = px.histogram(
            df,
            x=TARGET,
            nbins=45,
            color_discrete_sequence=["#2563eb"],
            title="Distribution of Flood Probability",
        )
        hist.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(hist, use_container_width=True)
    with right:
        top = artifacts["importances"].head(12)
        fig = px.bar(
            top.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Tealrose",
            title="Most Influential Model Signals",
        )
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Groups")
    group_rows = []
    for group, cols in FEATURE_CATEGORIES.items():
        present = [c for c in cols if c in df]
        if present:
            group_rows.append(
                {
                    "Group": group,
                    "Average score": round(float(df[present].mean(axis=1).mean()), 2),
                    "Signals": ", ".join(present),
                }
            )
    st.dataframe(pd.DataFrame(group_rows), hide_index=True, use_container_width=True)


def page_map(artifacts: Dict) -> None:
    st.title("Risk Atlas")
    st.caption("Regional average vs local vulnerability hotspots and clusters.")

    atlas = build_atlas()
    regional = artifacts["regional_mean"]

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Regional average", f"{regional:.3f}", "Baseline across all communities")
    with c2:
        metric_card("Hotspot communities", f"{int(atlas['hotspot'].sum()):,}", "Top decile of local risk gap")
    with c3:
        metric_card("Max local gap", f"+{atlas['risk_gap'].max():.3f}", "Highest divergence from regional mean")

    selected_band = st.multiselect(
        "Risk bands to display",
        ["Low", "Elevated", "High", "Severe"],
        default=["Elevated", "High", "Severe"],
    )
    filtered = atlas[atlas["risk_band"].astype(str).isin(selected_band)].copy()

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=filtered,
        get_position="[lon, lat]",
        get_radius="1200 + predicted_risk * 2600",
        get_fill_color="[255 * predicted_risk, 120 * (1 - predicted_risk), 80, 150]",
        get_line_color="[80, 80, 80]",
        line_width_min_pixels=0.4,
        pickable=True,
        opacity=0.78,
    )

    hotspot_layer = pdk.Layer(
        "ScatterplotLayer",
        data=filtered[filtered["hotspot"]],
        get_position="[lon, lat]",
        get_radius=4300,
        get_fill_color="[220, 38, 38, 80]",
        get_line_color="[220, 38, 38]",
        line_width_min_pixels=2,
        pickable=True,
    )

    deck = pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v9",
        initial_view_state=pdk.ViewState(
            latitude=float(filtered["lat"].mean()) if len(filtered) else 24.5,
            longitude=float(filtered["lon"].mean()) if len(filtered) else 90.5,
            zoom=6,
            pitch=35,
        ),
        layers=[layer, hotspot_layer],
        tooltip={
            "html": "<b>Community {community_id}</b><br/>Risk: {predicted_risk}<br/>Gap: {risk_gap}<br/>Cluster: {cluster}<br/>Band: {risk_band}",
            "style": {"backgroundColor": "#102a43", "color": "white"},
        },
    )
    st.pydeck_chart(deck, use_container_width=True)

    left, right = st.columns(2)
    with left:
        cluster_summary = (
            atlas.groupby("cluster", as_index=False)
            .agg(
                communities=("community_id", "count"),
                avg_risk=("predicted_risk", "mean"),
                avg_gap=("risk_gap", "mean"),
                hotspot_rate=("hotspot", "mean"),
            )
            .sort_values("avg_risk", ascending=False)
        )
        fig = px.bar(
            cluster_summary,
            x="cluster",
            y="avg_risk",
            color="hotspot_rate",
            color_continuous_scale="Reds",
            title="Cluster-Level Vulnerability",
            labels={"avg_risk": "Average risk", "cluster": "Cluster"},
        )
        fig.add_hline(y=regional, line_dash="dash", annotation_text="Regional average")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Most Uneven Hotspots")
        cols = ["community_id", "cluster", "predicted_risk", "risk_gap", "risk_band"]
        st.dataframe(
            atlas.sort_values("risk_gap", ascending=False)[cols].head(12),
            hide_index=True,
            use_container_width=True,
        )


def page_prediction(artifacts: Dict) -> None:
    st.title("Risk Prediction")
    st.caption("Create a community profile and estimate present plus near-future flood risk.")

    left, right = st.columns([0.9, 1.1])
    with left:
        values = profile_form(artifacts, "predict")

    score = predict_payload(values, artifacts)
    future_values = values.copy()
    for feature in ["MonsoonIntensity", "ClimateChange", "Urbanization", "WetlandLoss", "PopulationScore"]:
        if feature in future_values:
            future_values[feature] = min(
                float(artifacts["df"][feature].max()), future_values[feature] + 1
            )
    future_score = predict_payload(future_values, artifacts)
    label, cls = classify_risk(score)

    with right:
        st.markdown(f"### Current risk: <span class='{cls}'>{label}</span>", unsafe_allow_html=True)
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=score,
                delta={"reference": artifacts["regional_mean"]},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 0.45], "color": "#dcfce7"},
                        {"range": [0.45, 0.55], "color": "#fef3c7"},
                        {"range": [0.55, 0.65], "color": "#fed7aa"},
                        {"range": [0.65, 1], "color": "#fecaca"},
                    ],
                    "threshold": {
                        "line": {"color": "#991b1b", "width": 4},
                        "thickness": 0.75,
                        "value": artifacts["regional_mean"],
                    },
                },
                number={"valueformat": ".3f"},
            )
        )
        gauge.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(gauge, use_container_width=True)

        projection = pd.DataFrame(
            {
                "Scenario": ["Regional average", "Current profile", "Future stress projection"],
                "Risk": [artifacts["regional_mean"], score, future_score],
            }
        )
        fig = px.line(
            projection,
            x="Scenario",
            y="Risk",
            markers=True,
            range_y=[0, max(0.75, future_score + 0.05)],
            title="Near-Future Projection",
        )
        fig.update_traces(line=dict(width=4), marker=dict(size=11))
        st.plotly_chart(fig, use_container_width=True)


def page_explainability(artifacts: Dict) -> None:
    st.title("Explainability")
    st.caption("Why does the model consider one community more vulnerable than another?")

    col1, col2 = st.columns([0.9, 1.1])
    with col1:
        values = profile_form(artifacts, "explain")
        score = predict_payload(values, artifacts)
        label, cls = classify_risk(score)
        st.markdown(f"### Predicted risk: <span class='{cls}'>{score:.3f} - {label}</span>", unsafe_allow_html=True)

    with col2:
        explanation = top_explanations(values, artifacts)
        explanation["Effect"] = np.where(
            explanation["contribution"] >= 0, "Raises risk", "Lowers risk"
        )
        fig = px.bar(
            explanation.sort_values("contribution"),
            x="contribution",
            y="feature",
            orientation="h",
            color="Effect",
            color_discrete_map={"Raises risk": "#dc2626", "Lowers risk": "#059669"},
            title="Top Local Contributions",
        )
        fig.add_vline(x=0, line_width=1, line_color="#475569")
        fig.update_layout(height=460, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

        method = "SHAP TreeExplainer" if HAS_SHAP else "counterfactual baseline fallback"
        st.caption(f"Explanation method: {method}. Positive values push this community above its baseline risk.")


def page_what_if(artifacts: Dict) -> None:
    st.title("What-If Simulator")
    st.caption("Test adaptation strategies and quantify expected risk reduction.")

    left, right = st.columns([0.9, 1.1])
    with left:
        base = profile_form(artifacts, "whatif")
        selected = st.multiselect(
            "Adaptation strategies",
            list(STRATEGIES.keys()),
            default=["Drainage and stormwater upgrade", "Wetland and watershed restoration"],
        )
        intensity = st.slider("Implementation strength", 20, 100, 60, step=10)

    improved = apply_strategy(base, artifacts, selected, intensity)
    before = predict_payload(base, artifacts)
    after = predict_payload(improved, artifacts)
    reduction = before - after

    with right:
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Before", f"{before:.3f}", classify_risk(before)[0])
        with c2:
            metric_card("After", f"{after:.3f}", classify_risk(after)[0])
        with c3:
            metric_card("Risk reduction", f"{reduction:.3f}", f"{max(0, reduction / max(before, 1e-6)):.1%} relative")

        comparison = pd.DataFrame(
            {"Scenario": ["Before adaptation", "After adaptation"], "Risk": [before, after]}
        )
        fig = px.bar(
            comparison,
            x="Scenario",
            y="Risk",
            color="Scenario",
            color_discrete_sequence=["#b91c1c", "#047857"],
            range_y=[0, max(before, after, artifacts["regional_mean"]) + 0.08],
            title="Adaptation Impact",
        )
        fig.add_hline(y=artifacts["regional_mean"], line_dash="dash", annotation_text="Regional average")
        st.plotly_chart(fig, use_container_width=True)

        changed = [
            {
                "Signal": f,
                "Before": base[f],
                "After": improved[f],
                "Shift": improved[f] - base[f],
            }
            for f in artifacts["features"]
            if abs(improved[f] - base[f]) > 0
        ]
        st.dataframe(pd.DataFrame(changed), hide_index=True, use_container_width=True)


def recommendation_for_feature(feature: str) -> str:
    lookup = {
        "MonsoonIntensity": "pre-position flood response resources before peak monsoon windows",
        "TopographyDrainage": "prioritize local drainage redesign and retention basins",
        "RiverManagement": "strengthen river maintenance, dredging governance, and embankment monitoring",
        "Deforestation": "target upstream reforestation and erosion-control programs",
        "Urbanization": "tighten zoning in low-lying expansion corridors",
        "ClimateChange": "update design standards using forward-looking rainfall assumptions",
        "DamsQuality": "audit dam safety and maintenance backlogs",
        "Siltation": "fund desiltation where it reconnects river capacity and stormwater outlets",
        "AgriculturalPractices": "support soil retention, contour farming, and flood-compatible cropping",
        "Encroachments": "restore floodways and enforce no-build buffers",
        "IneffectiveDisasterPreparedness": "invest in drills, early warning reach, and shelter readiness",
        "DrainageSystems": "upgrade blocked or undersized drains in dense settlements",
        "CoastalVulnerability": "combine surge barriers, mangrove buffers, and evacuation planning",
        "Landslides": "stabilize slopes and monitor rainfall-triggered failure zones",
        "Watersheds": "coordinate watershed restoration across administrative boundaries",
        "DeterioratingInfrastructure": "repair critical roads, culverts, pumps, and bridges",
        "PopulationScore": "prioritize high-exposure communities for evacuation and relief access",
        "WetlandLoss": "protect and restore wetlands as natural flood storage",
        "InadequatePlanning": "move risk evidence into land-use and capital planning decisions",
        "PoliticalFactors": "create transparent funding rules for high-vulnerability localities",
    }
    return lookup.get(feature, "investigate this driver with local planners and field teams")


def page_insights(artifacts: Dict) -> None:
    st.title("Insights & Recommendations")
    st.caption("Actionable signals for decision-makers.")

    atlas = build_atlas()
    importances = artifacts["importances"]
    top_base = importances[importances["feature"].isin(artifacts["features"])].head(8)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Key Findings")
        st.markdown(
            f"""
            - The average regional flood probability is **{artifacts['regional_mean']:.3f}**, but hotspot communities rise as high as **{atlas['predicted_risk'].max():.3f}**.
            - **{int(atlas['hotspot'].sum()):,}** mapped communities sit in the top decile of local vulnerability gap.
            - The highest-risk cluster is **cluster {atlas.groupby('cluster')['predicted_risk'].mean().idxmax()}**, showing why a single regional average can hide local stress.
            - Model validation MAE is **{artifacts['metrics']['MAE']:.4f}**, suitable for demo triage and scenario ranking.
            """
        )

    with right:
        fig = px.treemap(
            top_base,
            path=["feature"],
            values="importance",
            color="importance",
            color_continuous_scale="RdYlGn_r",
            title="Priority Drivers",
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recommended Actions")
    recs = pd.DataFrame(
        {
            "Priority driver": top_base["feature"],
            "Recommended intervention": [recommendation_for_feature(f) for f in top_base["feature"]],
        }
    )
    st.dataframe(recs, hide_index=True, use_container_width=True)

    st.subheader("Responsible Use")
    st.warning(
        "This dashboard is decision support, not a replacement for field validation. "
        "The current dataset lacks real geography, so map locations are a reproducible demonstration layer. "
        "Before operational use, connect records to verified coordinates, administrative boundaries, exposure assets, and observed flood outcomes."
    )


def main() -> None:
    inject_css()
    artifacts = train_model()

    st.sidebar.title("Risk Navigator")
    st.sidebar.caption("AI dashboard for uneven environmental vulnerability")
    page = st.sidebar.radio(
        "Go to",
        [
            "Executive Overview",
            "Risk Atlas",
            "Risk Prediction",
            "Explainability",
            "What-If Simulator",
            "Insights & Recommendations",
        ],
    )
    st.sidebar.divider()
    st.sidebar.write("**Data source**")
    st.sidebar.code(artifacts["source"])
    st.sidebar.write("**Rows used for validation**")
    st.sidebar.write(f"{artifacts['metrics']['Validation rows']:,}")

    if page == "Executive Overview":
        page_overview(artifacts)
    elif page == "Risk Atlas":
        page_map(artifacts)
    elif page == "Risk Prediction":
        page_prediction(artifacts)
    elif page == "Explainability":
        page_explainability(artifacts)
    elif page == "What-If Simulator":
        page_what_if(artifacts)
    else:
        page_insights(artifacts)


if __name__ == "__main__":
    main()
