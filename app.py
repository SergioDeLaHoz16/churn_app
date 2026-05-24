"""
=============================================================================
  Customer Churn Prediction — Flask + Plotly Web Application
  Telecomunicaciones | Metodologia CRISP-DM
=============================================================================
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import json
import plotly
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  CARGA DE MODELOS Y DATOS
# ─────────────────────────────────────────────────────────────────────────────

with open("models/modelo_rf.pkl",  "rb") as f: rf       = pickle.load(f)
with open("models/modelo_lr.pkl",  "rb") as f: lr       = pickle.load(f)
with open("models/scaler.pkl",     "rb") as f: scaler   = pickle.load(f)
with open("models/features.pkl",   "rb") as f: FEATURES = pickle.load(f)
with open("data/app_data.json",    "r")  as f: APP_DATA = json.load(f)

DF_RAW = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DF_RAW["TotalCharges"] = pd.to_numeric(DF_RAW["TotalCharges"], errors="coerce").fillna(0)
DF_RAW["churn_bin"] = (DF_RAW["Churn"] == "Yes").astype(int)

# Paleta corporativa
C_CHURN    = "#EF5350"
C_NO_CHURN = "#42A5F5"
C_ALTO     = "#EF5350"
C_MEDIO    = "#FFA726"
C_BAJO     = "#66BB6A"
C_ACCENT   = "#7C4DFF"
BG         = "rgba(0,0,0,0)"

LAYOUT_BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG,
    font=dict(family="Inter, Segoe UI, sans-serif", color="#e0e0e0", size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    legend=dict(bgcolor="rgba(30,30,50,0.8)", bordercolor="#444", borderwidth=1),
)


def fig_to_json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS DE GRAFICAS
# ─────────────────────────────────────────────────────────────────────────────

def make_gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 13, "color": "#b0b0c0"}},
        number={"suffix": "%", "font": {"size": 26, "color": "#ffffff"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555", "tickfont": {"color": "#888"}},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": "rgba(40,40,60,0.6)",
            "borderwidth": 1, "bordercolor": "#444",
            "steps": [
                {"range": [0, 30],  "color": "rgba(102,187,106,0.15)"},
                {"range": [30, 60], "color": "rgba(255,167,38,0.15)"},
                {"range": [60, 100],"color": "rgba(239,83,80,0.15)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "value": value},
        },
    ))
    fig.update_layout(**LAYOUT_BASE, height=200, margin=dict(l=20, r=20, t=40, b=10))
    return fig_to_json(fig)


def make_churn_donut():
    labels = ["No Churn (73.5%)", "Churn (26.5%)"]
    values = [5174, 1869]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.62,
        marker=dict(colors=[C_NO_CHURN, C_CHURN],
                    line=dict(color="#1a1a2e", width=3)),
        textinfo="percent", hoverinfo="label+value",
        textfont=dict(size=13, color="#ffffff"),
    ))
    fig.add_annotation(
        text="7,043<br>clientes", x=0.5, y=0.5,
        font=dict(size=15, color="#ffffff"), showarrow=False, align="center"
    )
    fig.update_layout(**LAYOUT_BASE, height=280, showlegend=True,
                      title=dict(text="Distribucion de Churn", font=dict(size=14, color="#e0e0e0"), x=0.5))
    return fig_to_json(fig)


def make_churn_by_contract():
    data = APP_DATA["churn_by_contract"]
    contracts = list(data.keys())
    rates = [round(v * 100, 1) for v in data.values()]
    colors = [C_CHURN if r > 30 else C_MEDIO if r > 15 else C_BAJO for r in rates]
    fig = go.Figure(go.Bar(
        x=contracts, y=rates,
        marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{r}%" for r in rates], textposition="outside",
        textfont=dict(color="#e0e0e0"), hovertemplate="<b>%{x}</b><br>Churn: %{y}%<extra></extra>",
    ))
    fig.update_layout(**LAYOUT_BASE, height=300,
                      title=dict(text="Tasa de Churn por Tipo de Contrato", font=dict(size=14, color="#e0e0e0"), x=0.5),
                      yaxis=dict(title="Tasa de Churn (%)", gridcolor="#333", range=[0, 55]),
                      xaxis=dict(gridcolor="#333"))
    return fig_to_json(fig)


def make_churn_by_internet():
    data = APP_DATA["churn_by_internet"]
    labels = list(data.keys())
    rates  = [round(v * 100, 1) for v in data.values()]
    fig = go.Figure(go.Bar(
        y=labels, x=rates, orientation="h",
        marker=dict(color=[C_CHURN, C_BAJO, C_MEDIO],
                    line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{r}%" for r in rates], textposition="outside",
        textfont=dict(color="#e0e0e0"),
        hovertemplate="<b>%{y}</b><br>Churn: %{x}%<extra></extra>",
    ))
    fig.update_layout(**LAYOUT_BASE, height=280,
                      title=dict(text="Churn por Servicio de Internet", font=dict(size=14, color="#e0e0e0"), x=0.5),
                      xaxis=dict(title="Tasa de Churn (%)", gridcolor="#333", range=[0, 52]),
                      yaxis=dict(gridcolor="#333"))
    return fig_to_json(fig)


def make_tenure_distribution():
    t_churn    = APP_DATA["tenure_dist"]["churn"]
    t_no_churn = APP_DATA["tenure_dist"]["no_churn"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=t_churn, name="Churn", nbinsx=30,
        marker_color=C_CHURN, opacity=0.75,
        histnorm="probability density",
        hovertemplate="Meses: %{x}<br>Densidad: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Histogram(
        x=t_no_churn, name="No Churn", nbinsx=30,
        marker_color=C_NO_CHURN, opacity=0.65,
        histnorm="probability density",
        hovertemplate="Meses: %{x}<br>Densidad: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **LAYOUT_BASE, barmode="overlay", height=300,
        title=dict(text="Antiguedad (tenure) por Churn", font=dict(size=14, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Meses de Antiguedad", gridcolor="#333"),
        yaxis=dict(title="Densidad", gridcolor="#333"),
    )
    return fig_to_json(fig)


def make_charges_distribution():
    c_churn    = APP_DATA["charge_dist"]["churn"]
    c_no_churn = APP_DATA["charge_dist"]["no_churn"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=c_churn, name="Churn", nbinsx=30,
        marker_color=C_CHURN, opacity=0.75, histnorm="probability density",
        hovertemplate="Cargo: $%{x}<br>Densidad: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Histogram(
        x=c_no_churn, name="No Churn", nbinsx=30,
        marker_color=C_NO_CHURN, opacity=0.65, histnorm="probability density",
        hovertemplate="Cargo: $%{x}<br>Densidad: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **LAYOUT_BASE, barmode="overlay", height=300,
        title=dict(text="Cargo Mensual por Churn", font=dict(size=14, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Cargo Mensual ($)", gridcolor="#333"),
        yaxis=dict(title="Densidad", gridcolor="#333"),
    )
    return fig_to_json(fig)


def make_feature_importance():
    fi_vars = APP_DATA["feature_importance"]["vars"]
    fi_imp  = APP_DATA["feature_importance"]["imp"]
    # Ordenar de mayor a menor para barh
    paired = sorted(zip(fi_imp, fi_vars))
    imp_sorted = [p[0] for p in paired]
    var_sorted = [p[1] for p in paired]
    palette = px.colors.sequential.Plasma_r
    n = len(imp_sorted)
    colors = [palette[int(i / n * (len(palette) - 1))] for i in range(n)]
    fig = go.Figure(go.Bar(
        y=var_sorted, x=imp_sorted, orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.05)", width=1)),
        text=[f"{v:.4f}" for v in imp_sorted], textposition="outside",
        textfont=dict(color="#e0e0e0", size=10),
        hovertemplate="<b>%{y}</b><br>Importancia: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **LAYOUT_BASE, height=400,
        title=dict(text="Importancia de Variables — Random Forest (MDI)", font=dict(size=14, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Importancia Relativa", gridcolor="#333"),
        yaxis=dict(gridcolor="#333", tickfont=dict(size=10)),
    )
    return fig_to_json(fig)


def make_coef_chart():
    coef_vars = APP_DATA["coef"]["vars"]
    coef_vals = APP_DATA["coef"]["coef"]
    or_vals   = APP_DATA["coef"]["or"]
    colors = [C_CHURN if c > 0 else C_NO_CHURN for c in coef_vals]
    paired = sorted(zip(coef_vals, coef_vars, or_vals))
    cv_s = [p[0] for p in paired]
    vv_s = [p[1] for p in paired]
    or_s = [p[2] for p in paired]
    colors_s = [C_CHURN if c > 0 else C_NO_CHURN for c in cv_s]
    fig = go.Figure(go.Bar(
        y=vv_s, x=cv_s, orientation="h",
        marker=dict(color=colors_s, line=dict(color="rgba(255,255,255,0.05)", width=1)),
        text=[f"OR: {o:.2f}" for o in or_s], textposition="outside",
        textfont=dict(color="#e0e0e0", size=10),
        hovertemplate="<b>%{y}</b><br>Coef: %{x:.3f}<br>OR: %{text}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#aaaaaa", line_width=1.5)
    fig.update_layout(
        **LAYOUT_BASE, height=420,
        title=dict(text="Coeficientes — Regresion Logistica (Rojo=aumenta churn | Azul=reduce)", font=dict(size=13, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Coeficiente (log-odds)", gridcolor="#333"),
        yaxis=dict(gridcolor="#333", tickfont=dict(size=10)),
    )
    return fig_to_json(fig)


def make_roc_curves():
    fpr_lr = APP_DATA["roc"]["lr"]["fpr"]
    tpr_lr = APP_DATA["roc"]["lr"]["tpr"]
    fpr_rf = APP_DATA["roc"]["rf"]["fpr"]
    tpr_rf = APP_DATA["roc"]["rf"]["tpr"]
    auc_lr = APP_DATA["metrics"]["lr"]["auc"]
    auc_rf = APP_DATA["metrics"]["rf"]["auc"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr_lr, y=tpr_lr, mode="lines", name=f"Reg. Logistica (AUC={auc_lr:.3f})",
        line=dict(color=C_NO_CHURN, width=2.5),
        fill="tozeroy", fillcolor="rgba(66,165,245,0.06)",
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, mode="lines", name=f"Random Forest (AUC={auc_rf:.3f})",
        line=dict(color=C_CHURN, width=2.5),
        fill="tozeroy", fillcolor="rgba(239,83,80,0.06)",
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Aleatorio (AUC=0.500)",
        line=dict(color="#777", width=1.5, dash="dash"),
    ))
    fig.update_layout(
        **LAYOUT_BASE, height=380,
        title=dict(text="Curvas ROC — Comparacion de Modelos", font=dict(size=14, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Tasa Falsos Positivos (FPR)", gridcolor="#333", range=[0, 1]),
        yaxis=dict(title="Tasa Verdaderos Positivos (TPR)", gridcolor="#333", range=[0, 1.02]),
    )
    return fig_to_json(fig)


def make_confusion_matrix(model_key):
    cm = APP_DATA["cm"][model_key]
    cm_arr = np.array(cm)
    total  = cm_arr.sum()
    annot  = [[f"{cm[i][j]}<br>({cm[i][j]/total*100:.1f}%)" for j in range(2)] for i in range(2)]
    labels = ["No Churn", "Churn"]
    color_scale = [[0, "rgba(30,40,80,0.9)"], [0.5, "rgba(66,120,200,0.7)"], [1, "rgba(239,83,80,0.9)"]]
    fig = go.Figure(go.Heatmap(
        z=cm_arr, x=labels, y=labels,
        text=annot, texttemplate="%{text}", textfont=dict(size=13, color="white"),
        colorscale=color_scale, showscale=False,
        hovertemplate="Real: %{y}<br>Predicho: %{x}<br>N: %{z}<extra></extra>",
    ))
    name = "Regresion Logistica" if model_key == "lr" else "Random Forest"
    fig.update_layout(
        **LAYOUT_BASE, height=320,
        title=dict(text=f"Matriz de Confusion — {name}", font=dict(size=13, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Predicho", gridcolor="#333"),
        yaxis=dict(title="Real", gridcolor="#333"),
    )
    return fig_to_json(fig)


def make_risk_segmentation():
    rc = APP_DATA["risk_counts"]
    cats   = ["Alto", "Medio", "Bajo"]
    values = [rc.get(c, 0) for c in cats]
    colors = [C_ALTO, C_MEDIO, C_BAJO]
    fig = go.Figure(go.Bar(
        x=cats, y=values,
        marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{v:,}<br>({v/sum(values)*100:.1f}%)" for v in values],
        textposition="outside", textfont=dict(color="#e0e0e0"),
        hovertemplate="<b>Riesgo %{x}</b><br>Clientes: %{y:,}<extra></extra>",
    ))
    fig.update_layout(
        **LAYOUT_BASE, height=300,
        title=dict(text="Segmentacion por Nivel de Riesgo", font=dict(size=14, color="#e0e0e0"), x=0.5),
        yaxis=dict(title="Numero de Clientes", gridcolor="#333"),
        xaxis=dict(gridcolor="#333"),
    )
    return fig_to_json(fig)


def make_metrics_radar():
    metrics_lr = APP_DATA["metrics"]["lr"]
    metrics_rf = APP_DATA["metrics"]["rf"]
    cats = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    vals_lr = [metrics_lr["acc"], metrics_lr["prec"], metrics_lr["rec"], metrics_lr["f1"], metrics_lr["auc"]]
    vals_rf = [metrics_rf["acc"], metrics_rf["prec"], metrics_rf["rec"], metrics_rf["f1"], metrics_rf["auc"]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals_lr + [vals_lr[0]], theta=cats + [cats[0]],
        fill="toself", name="Reg. Logistica",
        line=dict(color=C_NO_CHURN, width=2),
        fillcolor="rgba(66,165,245,0.15)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=vals_rf + [vals_rf[0]], theta=cats + [cats[0]],
        fill="toself", name="Random Forest",
        line=dict(color=C_CHURN, width=2),
        fillcolor="rgba(239,83,80,0.15)",
    ))
    fig.update_layout(
        **LAYOUT_BASE, height=360,
        polar=dict(
            bgcolor="rgba(20,20,40,0.5)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#444", tickfont=dict(color="#888")),
            angularaxis=dict(gridcolor="#444", tickfont=dict(color="#ccc")),
        ),
        title=dict(text="Radar de Metricas — Comparacion de Modelos", font=dict(size=14, color="#e0e0e0"), x=0.5),
    )
    return fig_to_json(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  PREPROCESAMIENTO PARA PREDICCION
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_input(form_data):
    binary_map = {
        "gender": {"Female": 0, "Male": 1},
        "Partner": {"No": 0, "Yes": 1},
        "Dependents": {"No": 0, "Yes": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }
    ohe_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod",
    ]
    raw = {
        "SeniorCitizen":   int(form_data.get("SeniorCitizen", 0)),
        "tenure":          float(form_data.get("tenure", 1)),
        "MonthlyCharges":  float(form_data.get("MonthlyCharges", 50)),
        "TotalCharges":    float(form_data.get("tenure", 1)) * float(form_data.get("MonthlyCharges", 50)),
        "gender":          form_data.get("gender", "Male"),
        "Partner":         form_data.get("Partner", "No"),
        "Dependents":      form_data.get("Dependents", "No"),
        "PhoneService":    form_data.get("PhoneService", "Yes"),
        "PaperlessBilling":form_data.get("PaperlessBilling", "No"),
        "MultipleLines":   form_data.get("MultipleLines", "No"),
        "InternetService": form_data.get("InternetService", "DSL"),
        "OnlineSecurity":  form_data.get("OnlineSecurity", "No"),
        "OnlineBackup":    form_data.get("OnlineBackup", "No"),
        "DeviceProtection":form_data.get("DeviceProtection", "No"),
        "TechSupport":     form_data.get("TechSupport", "No"),
        "StreamingTV":     form_data.get("StreamingTV", "No"),
        "StreamingMovies": form_data.get("StreamingMovies", "No"),
        "Contract":        form_data.get("Contract", "Month-to-month"),
        "PaymentMethod":   form_data.get("PaymentMethod", "Electronic check"),
    }
    df_in = pd.DataFrame([raw])
    for col, mapping in binary_map.items():
        df_in[col] = df_in[col].map(mapping)
    df_enc = pd.get_dummies(df_in, columns=ohe_cols)
    for feat in FEATURES:
        if feat not in df_enc.columns:
            df_enc[feat] = 0
    df_enc = df_enc[FEATURES]
    return df_enc


def make_prob_gauge(prob_rf, prob_lr):
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "indicator"}, {"type": "indicator"}]])
    color_rf = C_ALTO if prob_rf > 0.6 else (C_MEDIO if prob_rf > 0.3 else C_BAJO)
    color_lr = C_ALTO if prob_lr > 0.6 else (C_MEDIO if prob_lr > 0.3 else C_BAJO)
    for col, prob, name, color in [(1, prob_rf, "Random Forest", color_rf), (2, prob_lr, "Reg. Logistica", color_lr)]:
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=prob * 100,
            title={"text": name, "font": {"size": 13, "color": "#b0b0c0"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#ffffff"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#555", "tickfont": {"color": "#888"}},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "rgba(40,40,60,0.6)",
                "steps": [
                    {"range": [0, 30],   "color": "rgba(102,187,106,0.2)"},
                    {"range": [30, 60],  "color": "rgba(255,167,38,0.2)"},
                    {"range": [60, 100], "color": "rgba(239,83,80,0.2)"},
                ],
                "threshold": {"line": {"color": color, "width": 3}, "value": prob * 100},
            },
        ), row=1, col=col)
    fig.update_layout(**LAYOUT_BASE, height=240,
                      title=dict(text="Probabilidad de Churn", font=dict(size=14, color="#e0e0e0"), x=0.5))
    return fig_to_json(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  RUTAS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    kpis = APP_DATA["kpis"]
    plots = {
        "donut":    make_churn_donut(),
        "contract": make_churn_by_contract(),
        "internet": make_churn_by_internet(),
        "tenure":   make_tenure_distribution(),
        "charges":  make_charges_distribution(),
        "risk_seg": make_risk_segmentation(),
    }
    return render_template("dashboard.html", kpis=kpis, plots=plots)


@app.route("/modelos")
def modelos():
    plots = {
        "roc":     make_roc_curves(),
        "radar":   make_metrics_radar(),
        "cm_lr":   make_confusion_matrix("lr"),
        "cm_rf":   make_confusion_matrix("rf"),
        "fi":      make_feature_importance(),
        "coef":    make_coef_chart(),
    }
    metrics = APP_DATA["metrics"]
    return render_template("modelos.html", plots=plots, metrics=metrics)


@app.route("/prediccion", methods=["GET", "POST"])
def prediccion():
    result = None
    if request.method == "POST":
        df_in  = preprocess_input(request.form)
        df_sc  = scaler.transform(df_in)
        prob_rf = float(rf.predict_proba(df_in)[0][1])
        prob_lr = float(lr.predict_proba(df_sc)[0][1])
        nivel   = "Alto" if prob_rf > 0.6 else ("Medio" if prob_rf > 0.3 else "Bajo")
        color_map = {"Alto": "#EF5350", "Medio": "#FFA726", "Bajo": "#66BB6A"}
        acciones = {
            "Alto": [
                "Llamada inmediata del agente de retencion",
                "Ofrecer descuento del 15-20% en cargo mensual",
                "Proponer migracion a contrato anual con beneficio adicional",
                "Asignar soporte tecnico dedicado (30 dias)",
            ],
            "Medio": [
                "Enviar encuesta de satisfaccion (NPS)",
                "Ofrecer servicio adicional gratuito por 1 mes",
                "Recordatorio de beneficios del plan actual",
                "Seguimiento proactivo en 15 dias",
            ],
            "Bajo": [
                "Incluir en programa de lealtad / puntos",
                "Ofrecer upgrade o servicio premium con descuento",
                "Comunicacion de nuevos servicios disponibles",
                "Encuesta de satisfaccion trimestral",
            ],
        }
        gauge_json = make_prob_gauge(prob_rf, prob_lr)
        result = {
            "prob_rf": round(prob_rf * 100, 1),
            "prob_lr": round(prob_lr * 100, 1),
            "nivel":   nivel,
            "color":   color_map[nivel],
            "acciones": acciones[nivel],
            "gauge":   gauge_json,
        }
    return render_template("prediccion.html", result=result)


def _build_risk_df():
    """Construye una vez el DataFrame completo con columna 'risk' calculada por RF."""
    dc = DF_RAW.copy()
    dc["TotalCharges"] = pd.to_numeric(dc["TotalCharges"], errors="coerce").fillna(0)
    # Preprocesamiento identico al entrenamiento
    for col, mapping in {"gender":{"Female":0,"Male":1},"Partner":{"No":0,"Yes":1},
        "Dependents":{"No":0,"Yes":1},"PhoneService":{"No":0,"Yes":1},
        "PaperlessBilling":{"No":0,"Yes":1}}.items():
        if col in dc.columns:
            dc[col] = dc[col].map(mapping)
    drop_cols = [c for c in ["customerID","Churn","churn_bin"] if c in dc.columns]
    dc.drop(columns=drop_cols, inplace=True)
    ohe = ["MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
           "DeviceProtection","TechSupport","StreamingTV","StreamingMovies","Contract","PaymentMethod"]
    dc = pd.get_dummies(dc, columns=[c for c in ohe if c in dc.columns], drop_first=True)
    for feat in FEATURES:
        if feat not in dc.columns:
            dc[feat] = 0
    X_full = dc[FEATURES]
    proba  = rf.predict_proba(X_full)[:, 1]
    # Añadir probabilidad y nivel de riesgo al DataFrame ORIGINAL (con columnas legibles)
    df_out = DF_RAW.copy()
    df_out["TotalCharges"] = pd.to_numeric(df_out["TotalCharges"], errors="coerce").fillna(0)
    df_out["churn_prob"] = proba
    df_out["risk"] = pd.cut(
        proba, bins=[0, 0.30, 0.60, 1.0],
        labels=["Bajo", "Medio", "Alto"]
    ).astype(str)          # <-- convertir a str elimina el tipo Categorical
    return df_out


# Cache del DataFrame con riesgo calculado (se construye una sola vez)
_DF_RISK = None

def _get_risk_df():
    global _DF_RISK
    if _DF_RISK is None:
        _DF_RISK = _build_risk_df()
    return _DF_RISK


@app.route("/segmentacion")
def segmentacion():
    plots = {
        "risk_bar":    make_risk_segmentation(),
        "tenure_box":  _make_tenure_box(),
        "charge_box":  _make_charge_box(),
        "scatter":     _make_scatter(),
    }
    profiles = APP_DATA.get("risk_profiles", {})
    return render_template("segmentacion.html", plots=plots, profiles=profiles)


def _make_tenure_box():
    df_risk = _get_risk_df()
    order   = ["Alto", "Medio", "Bajo"]
    palette = {"Alto": C_ALTO, "Medio": C_MEDIO, "Bajo": C_BAJO}
    fig = go.Figure()
    for level in order:
        subset = df_risk[df_risk["risk"] == level]["tenure"]
        fig.add_trace(go.Box(
            y=subset, name=level,
            marker_color=palette[level],
            boxmean=True,
            hovertemplate="Riesgo: " + level + "<br>Meses: %{y}<extra></extra>",
        ))
    fig.update_layout(**LAYOUT_BASE, height=320,
                      title=dict(text="Antiguedad por Nivel de Riesgo", font=dict(size=14, color="#e0e0e0"), x=0.5),
                      yaxis=dict(title="Antiguedad (meses)", gridcolor="#333"),
                      xaxis=dict(gridcolor="#333"))
    return fig_to_json(fig)


def _make_charge_box():
    df_risk = _get_risk_df()
    order   = ["Alto", "Medio", "Bajo"]
    palette = {"Alto": C_ALTO, "Medio": C_MEDIO, "Bajo": C_BAJO}
    fig = go.Figure()
    for level in order:
        subset = df_risk[df_risk["risk"] == level]["MonthlyCharges"]
        fig.add_trace(go.Box(
            y=subset, name=level,
            marker_color=palette[level],
            boxmean=True,
            hovertemplate="Riesgo: " + level + "<br>Cargo: $%{y:.0f}<extra></extra>",
        ))
    fig.update_layout(**LAYOUT_BASE, height=320,
                      title=dict(text="Cargo Mensual por Nivel de Riesgo", font=dict(size=14, color="#e0e0e0"), x=0.5),
                      yaxis=dict(title="Cargo Mensual ($)", gridcolor="#333"),
                      xaxis=dict(gridcolor="#333"))
    return fig_to_json(fig)


def _make_scatter():
    df_risk = _get_risk_df()
    df_plot = df_risk.dropna(subset=["risk"]).sample(min(1500, len(df_risk)), random_state=42)
    palette = {"Alto": C_ALTO, "Medio": C_MEDIO, "Bajo": C_BAJO}
    fig = go.Figure()
    for level in ["Alto", "Medio", "Bajo"]:
        sub = df_plot[df_plot["risk"] == level]
        fig.add_trace(go.Scatter(
            x=sub["tenure"], y=sub["MonthlyCharges"],
            mode="markers", name=level,
            marker=dict(color=palette[level], size=5, opacity=0.6,
                        line=dict(width=0)),
            hovertemplate="Antiguedad: %{x} m<br>Cargo: $%{y:.0f}<extra></extra>",
        ))
    fig.update_layout(
        **LAYOUT_BASE, height=360,
        title=dict(text="Mapa de Riesgo: Antiguedad vs Cargo Mensual", font=dict(size=14, color="#e0e0e0"), x=0.5),
        xaxis=dict(title="Antiguedad (meses)", gridcolor="#333"),
        yaxis=dict(title="Cargo Mensual ($)", gridcolor="#333"),
    )
    return fig_to_json(fig)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Customer Churn App — Flask + Plotly")
    print("  http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
