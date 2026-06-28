# ============================================================
#   SEMICONDUCTOR YIELD PREDICTION — STREAMLIT APP
#   File: app.py
#   Run: streamlit run app.py
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ── CONFIGURATION ────────────────────────────────────────────
MODEL_PATH  = "models/yield_model.pkl"
DATA_PATH   = "data/semiconductor_yield.csv"
REPORT_DIR  = "reports"

FEATURES = [
    'temperature', 'pressure', 'voltage',
    'etching_duration', 'deposition_thickness',
    'gas_flow_rate', 'spin_speed', 'humidity',
    'wafer_rotation', 'plasma_power'
]

# Display names for each feature (shown in UI)
FEATURE_LABELS = {
    'temperature':          '🌡️ Temperature (°C)',
    'pressure':             '⚗️ Pressure (mTorr)',
    'voltage':              '⚡ Voltage (V)',
    'etching_duration':     '⏱️ Etching Duration (s)',
    'deposition_thickness': '📏 Deposition Thickness (nm)',
    'gas_flow_rate':        '💨 Gas Flow Rate (sccm)',
    'spin_speed':           '🌀 Spin Speed (RPM)',
    'humidity':             '💧 Humidity (%)',
    'wafer_rotation':       '🔄 Wafer Rotation (RPM)',
    'plasma_power':         '⚛️ Plasma Power (W)',
}

# Ideal values for each parameter
IDEAL_VALUES = {
    'temperature': 900, 'pressure': 300, 'voltage': 3.5,
    'etching_duration': 60, 'deposition_thickness': 100,
    'gas_flow_rate': 50, 'spin_speed': 3000, 'humidity': 25,
    'wafer_rotation': 20, 'plasma_power': 500,
}

# Min/Max ranges for sliders
PARAM_RANGES = {
    'temperature':          (750,  1050, 900,  1.0),
    'pressure':             (150,  500,  300,  1.0),
    'voltage':              (2.8,  4.2,  3.5,  0.01),
    'etching_duration':     (30,   90,   60,   0.5),
    'deposition_thickness': (80,   120,  100,  0.1),
    'gas_flow_rate':        (25,   80,   50,   0.5),
    'spin_speed':           (2000, 4000, 3000, 10.0),
    'humidity':             (10,   60,   25,   0.5),
    'wafer_rotation':       (10,   35,   20,   0.5),
    'plasma_power':         (350,  650,  500,  5.0),
}

# Yield category colors
CATEGORY_COLORS = {
    'Excellent': '#00C853',
    'Good':      '#64DD17',
    'Moderate':  '#FF6D00',
    'Poor':      '#D50000',
}

MODEL_COLORS = {
    'Random Forest':  '#3B82F6',
    'XGBoost':        '#F59E0B',
    'Neural Network': '#A855F7',
}


# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title = "Yield Prediction AI",
    page_icon  = "🏭",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── STYLING ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

.stApp { background: linear-gradient(135deg, #0A0E17 0%, #0D1526 100%); color: #F1F5F9; }

.yield-card {
    background: #111827; border: 1px solid #1E2D40;
    border-radius: 16px; padding: 28px; text-align: center;
    margin: 8px 0;
}
.yield-number {
    font-size: 4rem; font-weight: 900; line-height: 1;
    font-family: 'JetBrains Mono', monospace;
}
.category-badge {
    display: inline-block; padding: 8px 24px;
    border-radius: 50px; font-size: 0.9rem;
    font-weight: 700; letter-spacing: 0.1em;
    margin-top: 10px;
}
.metric-box {
    background: #111827; border: 1px solid #1E2D40;
    border-radius: 12px; padding: 16px; text-align: center;
}
.metric-val {
    font-size: 1.6rem; font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
}
.metric-label {
    font-size: 0.75rem; color: #64748B;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-top: 4px;
}
.info-box {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 12px; padding: 16px 20px;
    margin: 10px 0; font-size: 0.88rem; color: #94A3B8;
    line-height: 1.7;
}
.param-status {
    font-size: 0.78rem; padding: 3px 10px;
    border-radius: 50px; font-weight: 600;
    display: inline-block; margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)


# ── LOAD MODEL ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


# ── PREDICTION FUNCTION ──────────────────────────────────────
def predict_yield(params_dict, model_data):
    """
    Takes process parameters and returns yield predictions
    from all 3 models plus an ensemble average.
    """
    # Create a DataFrame with one row (our input parameters)
    input_df = pd.DataFrame([params_dict])[FEATURES]

    # Scale using the same scaler from training
    input_scaled = model_data['scaler'].transform(input_df)

    predictions = {}
    model_display = {
        'rf': 'Random Forest',
        'xgb': 'XGBoost',
        'nn': 'Neural Network'
    }

    # Get prediction from each model
    for key, model in model_data['models'].items():
        pred = model.predict(input_scaled)[0]
        pred = np.clip(pred, 0, 100)  # Keep between 0-100%
        predictions[model_display[key]] = round(float(pred), 2)

    # Ensemble = average of all 3 models
    ensemble = np.mean(list(predictions.values()))
    predictions['Ensemble'] = round(float(ensemble), 2)

    return predictions


def categorize_yield(y):
    """Convert yield % to category label."""
    if y >= 85:   return "Excellent"
    elif y >= 70: return "Good"
    elif y >= 55: return "Moderate"
    else:         return "Poor"


def get_param_status(param_name, value):
    """Check if a parameter is within ideal range."""
    ideal = IDEAL_VALUES[param_name]
    deviation = abs(value - ideal) / ideal * 100
    if deviation < 5:    return "✅ Optimal", "#00C853"
    elif deviation < 15: return "⚠️ Acceptable", "#FF6D00"
    else:                return "❌ Out of Range", "#D50000"


# ============================================================
# MAIN APP
# ============================================================
def main():

    model_data = load_model()
    df         = load_data()

    # ── HERO HEADER ──────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding:40px 0 24px'>
        <div style='font-size:0.8rem; color:#3B82F6; font-weight:700;
                    letter-spacing:0.12em; text-transform:uppercase; margin-bottom:12px'>
            🏭 Industrial AI · Semiconductor Manufacturing · Yield Optimization
        </div>
        <h1 style='font-size:2.8rem; font-weight:900;
                   background:linear-gradient(135deg,#F1F5F9,#3B82F6,#F59E0B);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                   background-clip:text; line-height:1.1; margin-bottom:12px'>
            Semiconductor Yield Prediction
        </h1>
        <p style='color:#94A3B8; font-size:1rem; max-width:650px; margin:0 auto'>
            Enter manufacturing process parameters and our AI will predict 
            the expected chip yield — helping engineers optimize production 
            before manufacturing even begins.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if model_data is None:
        st.error("⚠️ Model not found. Please run `python train_model.py` first.")
        st.stop()

    # ── TABS ─────────────────────────────────────────────────
    # Tabs are like pages within the app
    tab1, tab2, tab3 = st.tabs([
        "🎯 Yield Predictor",
        "📊 Model Performance",
        "🔍 Data Analysis"
    ])


    # ════════════════════════════════════════════════════════
    # TAB 1: YIELD PREDICTOR
    # ════════════════════════════════════════════════════════
    with tab1:
        st.markdown("### ⚙️ Set Process Parameters")
        st.markdown("""
        <div class='info-box'>
        Adjust the sliders below to match your manufacturing process settings.
        The AI will instantly predict the expected yield percentage.
        Green = optimal range | Orange = acceptable | Red = out of range
        </div>
        """, unsafe_allow_html=True)

        # ── PARAMETER SLIDERS ─────────────────────────────
        # Two columns of sliders
        col1, col2 = st.columns(2)
        params = {}
        feature_list = list(PARAM_RANGES.keys())

        for i, feat in enumerate(feature_list):
            min_v, max_v, default, step = PARAM_RANGES[feat]
            label = FEATURE_LABELS[feat]
            status, status_color = get_param_status(
                feat, IDEAL_VALUES[feat]
            )

            # Alternate between left and right columns
            col = col1 if i % 2 == 0 else col2

            with col:
                value = st.slider(
                    label,
                    min_value  = float(min_v),
                    max_value  = float(max_v),
                    value      = float(default),
                    step       = float(step),
                    key        = f"slider_{feat}"
                )
                params[feat] = value

                # Show status badge
                s_text, s_color = get_param_status(feat, value)
                st.markdown(
                    f"<span class='param-status' style='background:{s_color}22;"
                    f"color:{s_color};border:1px solid {s_color}44'>{s_text}</span>",
                    unsafe_allow_html=True
                )

        # ── PREDICT BUTTON ────────────────────────────────
        st.markdown("---")
        col_btn = st.columns([1, 2, 1])[1]
        with col_btn:
            predict_btn = st.button(
                "🚀 Predict Yield",
                use_container_width=True,
                type="primary"
            )

        # ── RESULTS ───────────────────────────────────────
        if predict_btn:
            with st.spinner("Running AI models..."):
                predictions = predict_yield(params, model_data)

            ensemble_yield = predictions['Ensemble']
            category       = categorize_yield(ensemble_yield)
            cat_color      = CATEGORY_COLORS[category]

            st.markdown("---")
            st.markdown("### 🎯 Prediction Results")

            # Main yield card
            c1, c2, c3 = st.columns([1, 1.5, 1])
            with c2:
                st.markdown(f"""
                <div class='yield-card' style='border-top:4px solid {cat_color}'>
                    <div style='font-size:0.85rem; color:#64748B;
                                text-transform:uppercase; letter-spacing:0.1em'>
                        PREDICTED YIELD
                    </div>
                    <div class='yield-number' style='color:{cat_color}'>
                        {ensemble_yield:.1f}%
                    </div>
                    <div class='category-badge'
                         style='background:{cat_color}22; color:{cat_color};
                                border:1px solid {cat_color}55'>
                        {category.upper()}
                    </div>
                    <div style='color:#475569; font-size:0.8rem; margin-top:10px'>
                        Ensemble of 3 AI Models
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Individual model predictions
            st.markdown("#### Per-Model Predictions")
            m_cols = st.columns(3)
            model_keys_display = ['Random Forest', 'XGBoost', 'Neural Network']

            for col, mname in zip(m_cols, model_keys_display):
                val   = predictions[mname]
                mcat  = categorize_yield(val)
                mcolor = CATEGORY_COLORS[mcat]
                m_color_chart = MODEL_COLORS[mname]
                with col:
                    st.markdown(f"""
                    <div class='metric-box' style='border-left:4px solid {m_color_chart}'>
                        <div style='font-size:0.78rem; color:#64748B; margin-bottom:6px'>
                            {mname}
                        </div>
                        <div class='metric-val' style='color:{mcolor}'>{val:.1f}%</div>
                        <div style='font-size:0.75rem; color:{mcolor};
                                    margin-top:4px'>{mcat}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Gauge chart using plotly
            st.markdown("#### Yield Gauge")
            fig_gauge = go.Figure(go.Indicator(
                mode  = "gauge+number+delta",
                value = ensemble_yield,
                delta = {'reference': 70, 'valueformat': '.1f'},
                title = {'text': "Predicted Yield (%)",
                         'font': {'color': 'white', 'size': 16}},
                number = {'font': {'color': cat_color, 'size': 48},
                          'suffix': '%'},
                gauge = {
                    'axis': {
                        'range': [0, 100],
                        'tickcolor': '#94A3B8',
                        'tickfont': {'color': '#94A3B8'}
                    },
                    'bar': {'color': cat_color},
                    'bgcolor': '#1E2D40',
                    'bordercolor': '#1E2D40',
                    'steps': [
                        {'range': [0,  55], 'color': 'rgba(213,0,0,0.13)'},
                        {'range': [55, 70], 'color': 'rgba(255,109,0,0.13)'},
                        {'range': [70, 85], 'color': 'rgba(100,221,23,0.13)'},
                        {'range': [85, 100],'color': 'rgba(0,200,83,0.13)'},
                    ],
                        
                    
                    'threshold': {
                        'line': {'color': 'white', 'width': 3},
                        'thickness': 0.8, 'value': 70
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor = '#111827',
                plot_bgcolor  = '#111827',
                font          = {'color': 'white'},
                height        = 300,
                margin        = dict(t=40, b=20, l=30, r=30)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Parameter deviation chart
            st.markdown("#### Parameter Analysis")
            deviations = []
            for feat in FEATURES:
                ideal   = IDEAL_VALUES[feat]
                current = params[feat]
                dev_pct = (current - ideal) / ideal * 100
                deviations.append({
                    'Parameter': FEATURE_LABELS[feat].split(' ', 1)[1],
                    'Deviation': dev_pct,
                    'Color':     '#00C853' if abs(dev_pct) < 5
                                 else '#FF6D00' if abs(dev_pct) < 15
                                 else '#D50000'
                })
            dev_df = pd.DataFrame(deviations).sort_values(
                'Deviation', key=abs, ascending=True
            )
            fig_dev = go.Figure(go.Bar(
                x          = dev_df['Deviation'],
                y          = dev_df['Parameter'],
                orientation= 'h',
                marker_color = dev_df['Color'],
            ))
            fig_dev.add_vline(x=0, line_color='white', line_width=1)
            fig_dev.add_vline(x=5,  line_color='#00C853',
                              line_dash='dash', line_width=1)
            fig_dev.add_vline(x=-5, line_color='#00C853',
                              line_dash='dash', line_width=1)
            fig_dev.update_layout(
                title       = 'Deviation from Ideal Values (%)',
                paper_bgcolor='#111827', plot_bgcolor='#111827',
                font        = {'color': '#94A3B8'},
                xaxis_title = 'Deviation from Ideal (%)',
                height      = 380,
                margin      = dict(t=50, b=30, l=30, r=30),
                xaxis       = dict(gridcolor='#1E2D40', zerolinecolor='white'),
                yaxis       = dict(gridcolor='#1E2D40'),
            )
            st.plotly_chart(fig_dev, use_container_width=True)

            # Recommendation box
            st.markdown("#### 💡 AI Recommendation")
            worst_param = dev_df.iloc[-1]
            if abs(worst_param['Deviation']) > 15:
                st.markdown(f"""
                <div class='info-box' style='border-color:rgba(213,0,0,0.3);
                     background:rgba(213,0,0,0.06)'>
                    ⚠️ <b style='color:#F1F5F9'>Critical Parameter Alert:</b><br>
                    <b>{worst_param['Parameter']}</b> is 
                    <b style='color:#D50000'>{abs(worst_param['Deviation']):.1f}%
                    {"above" if worst_param['Deviation'] > 0 else "below"} ideal.</b>
                    Adjust this parameter first to improve yield significantly.
                    Expected yield improvement: <b style='color:#00C853'>
                    +{min(15, abs(worst_param['Deviation'])*0.3):.1f}%</b>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='info-box' style='border-color:rgba(0,200,83,0.3);
                     background:rgba(0,200,83,0.06)'>
                    ✅ <b style='color:#F1F5F9'>All parameters within acceptable range.</b><br>
                    Current settings predict <b style='color:{cat_color}'>
                    {ensemble_yield:.1f}% yield ({category})</b>.
                    Fine-tune voltage and temperature toward ideal values
                    for potential improvement.
                </div>
                """, unsafe_allow_html=True)


    # ════════════════════════════════════════════════════════
    # TAB 2: MODEL PERFORMANCE
    # ════════════════════════════════════════════════════════
    with tab2:
        st.markdown("### 📊 Model Performance Dashboard")

        # Load results JSON
        results_path = f"{REPORT_DIR}/results.json"
        if os.path.exists(results_path):
            with open(results_path) as f:
                results_data = json.load(f)

            # Model comparison metrics
            st.markdown("#### Model Comparison")
            models_data = results_data['models']
            m_cols = st.columns(len(models_data))

            for col, (mname, metrics) in zip(m_cols, models_data.items()):
                mcolor = MODEL_COLORS.get(mname, '#3B82F6')
                is_best = mname == results_data['best_model']
                with col:
                    st.markdown(f"""
                    <div class='metric-box' style='border-top:3px solid {mcolor}'>
                        <div style='font-size:0.8rem; color:{mcolor};
                                    font-weight:700; margin-bottom:8px'>
                            {mname} {'🏆' if is_best else ''}
                        </div>
                        <div class='metric-val' style='color:#F1F5F9'>
                            {metrics['r2']:.4f}
                        </div>
                        <div class='metric-label'>R² Score</div>
                        <div style='margin-top:12px; font-size:0.85rem; color:#94A3B8'>
                            MAE: <b style='color:white'>{metrics['mae']:.2f}%</b><br>
                            RMSE: <b style='color:white'>{metrics['rmse']:.2f}%</b>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Feature importance chart
            st.markdown("#### 🔍 Feature Importance")
            st.markdown("""
            <div class='info-box'>
            This shows which manufacturing parameters have the biggest impact on yield.
            Higher = more important. Focus on improving high-importance parameters first.
            </div>
            """, unsafe_allow_html=True)

            importance = results_data['feature_importance']
            imp_df     = pd.DataFrame(
                list(importance.items()),
                columns=['Feature', 'Importance']
            ).sort_values('Importance', ascending=True)

            imp_df['Feature'] = imp_df['Feature'].map(
                lambda x: FEATURE_LABELS.get(x, x).split(' ', 1)[1]
            )
            imp_df['Color'] = [
                '#F59E0B' if i >= len(imp_df)-2
                else '#3B82F6' if i >= len(imp_df)-5
                else '#475569'
                for i in range(len(imp_df))
            ]
            fig_imp = go.Figure(go.Bar(
                x            = imp_df['Importance'] * 100,
                y            = imp_df['Feature'],
                orientation  = 'h',
                marker_color = imp_df['Color'],
                text         = [f"{v*100:.1f}%" for v in imp_df['Importance']],
                textposition = 'outside',
                textfont     = {'color': 'white'},
            ))
            fig_imp.update_layout(
                paper_bgcolor = '#111827', plot_bgcolor = '#111827',
                font          = {'color': '#94A3B8'},
                xaxis_title   = 'Importance (%)',
                height        = 420,
                margin        = dict(t=30, b=30, l=30, r=60),
                xaxis         = dict(gridcolor='#1E2D40'),
                yaxis         = dict(gridcolor='#1E2D40'),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        # Show saved charts
        st.markdown("#### 📈 Training Visualizations")
        chart_cols = st.columns(2)
        charts = [
            (f"{REPORT_DIR}/model_dashboard.png",    "Model Dashboard"),
            (f"{REPORT_DIR}/correlation_heatmap.png","Correlation Heatmap"),
            (f"{REPORT_DIR}/residual_plots.png",     "Residual Analysis"),
        ]
        for i, (path, title) in enumerate(charts):
            if os.path.exists(path):
                col = chart_cols[i % 2]
                with col:
                    st.markdown(f"**{title}**")
                    st.image(path, use_container_width=True)


    # ════════════════════════════════════════════════════════
    # TAB 3: DATA ANALYSIS
    # ════════════════════════════════════════════════════════
    with tab3:
        st.markdown("### 🔍 Manufacturing Data Analysis")

        if df is not None:
            # Key stats
            st.markdown("#### Dataset Overview")
            s1, s2, s3, s4, s5 = st.columns(5)
            for col, (label, val, color) in zip(
                [s1, s2, s3, s4, s5],
                [
                    ("Total Batches",   f"{len(df):,}",                '#3B82F6'),
                    ("Avg Yield",       f"{df['yield_percentage'].mean():.1f}%",'#10B981'),
                    ("Best Yield",      f"{df['yield_percentage'].max():.1f}%", '#F59E0B'),
                    ("Worst Yield",     f"{df['yield_percentage'].min():.1f}%", '#EF4444'),
                    ("Parameters",      "10",                           '#A855F7'),
                ]
            ):
                with col:
                    st.markdown(f"""
                    <div class='metric-box'>
                        <div class='metric-val' style='color:{color}'>{val}</div>
                        <div class='metric-label'>{label}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Yield distribution
            st.markdown("#### Yield Distribution")
            fig_dist = px.histogram(
                df, x='yield_percentage', nbins=40,
                color='yield_category',
                color_discrete_map=CATEGORY_COLORS,
                title='Distribution of Manufacturing Yield',
                labels={'yield_percentage': 'Yield (%)',
                        'count': 'Number of Batches'},
            )
            fig_dist.update_layout(
                paper_bgcolor='#111827', plot_bgcolor='#111827',
                font={'color':'#94A3B8'}, height=380,
                xaxis=dict(gridcolor='#1E2D40'),
                yaxis=dict(gridcolor='#1E2D40'),
                legend=dict(bgcolor='#111827'),
                margin=dict(t=50,b=30,l=30,r=30)
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            # Scatter: most important feature vs yield
            st.markdown("#### Voltage vs Yield (Most Important Feature)")
            fig_scatter = px.scatter(
                df, x='voltage', y='yield_percentage',
                color='yield_category',
                color_discrete_map=CATEGORY_COLORS,
                title='Voltage vs Yield — See how voltage controls yield',
                labels={'voltage':'Voltage (V)',
                        'yield_percentage':'Yield (%)'},
                opacity=0.6,
            )
            fig_scatter.update_layout(
                paper_bgcolor='#111827', plot_bgcolor='#111827',
                font={'color':'#94A3B8'}, height=380,
                xaxis=dict(gridcolor='#1E2D40'),
                yaxis=dict(gridcolor='#1E2D40'),
                legend=dict(bgcolor='#111827'),
                margin=dict(t=50,b=30,l=30,r=30)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Category pie chart
            st.markdown("#### Yield Category Breakdown")
            cat_counts = df['yield_category'].value_counts()
            fig_pie = go.Figure(go.Pie(
                labels  = cat_counts.index,
                values  = cat_counts.values,
                marker  = dict(colors=[CATEGORY_COLORS[c]
                               for c in cat_counts.index]),
                hole    = 0.4,
                textinfo= 'label+percent',
                textfont= dict(color='white', size=12),
            ))
            fig_pie.update_layout(
                paper_bgcolor='#111827', plot_bgcolor='#111827',
                font={'color':'#94A3B8'}, height=380,
                legend=dict(bgcolor='#111827', font=dict(color='white')),
                margin=dict(t=30,b=30,l=30,r=30)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            # Raw data table
            st.markdown("#### 📋 Sample Data")
            st.markdown("""
            <div class='info-box'>
            Showing first 20 rows of the manufacturing dataset.
            Each row = one batch of chips with its process parameters and resulting yield.
            </div>
            """, unsafe_allow_html=True)
            st.dataframe(
                df.head(20).style.background_gradient(
                    subset=['yield_percentage'],
                    cmap='RdYlGn'
                ),
                use_container_width=True
            )

    # ── SIDEBAR ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏭 Yield Prediction AI")
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        <div class='info-box'>
        This system predicts semiconductor manufacturing yield using 
        3 AI models trained on 2,000 manufacturing simulations.<br><br>
        <b>Models:</b><br>
        🔵 Random Forest<br>
        🟡 XGBoost<br>
        🟣 Neural Network
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Yield Categories")
        for cat, color in CATEGORY_COLORS.items():
            ranges = {
                'Excellent': '≥ 85%',
                'Good':      '70–85%',
                'Moderate':  '55–70%',
                'Poor':      '< 55%'
            }
            st.markdown(
                f"<span style='color:{color}'>●</span> "
                f"<b style='color:#F1F5F9'>{cat}</b> "
                f"<span style='color:#475569'>— {ranges[cat]}</span>",
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.markdown("### Quick Tips")
        st.markdown("""
        <div class='info-box'>
        💡 <b>Voltage</b> is the #1 factor<br>
        Keep it close to <b>3.5V</b><br><br>
        💡 <b>Temperature</b> is #2<br>
        Target range: <b>875–925°C</b><br><br>
        💡 <b>Humidity</b> should be low<br>
        Keep below <b>35%</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style='text-align:center; color:#334155; font-size:0.78rem'>
        Semiconductor Yield AI<br>
        CNN · XGBoost · Neural Network
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

