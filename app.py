# HeartWise — Heart Disease Risk Prediction Application

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from preprocess import preprocess

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HeartWise — Know Your Heart",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    model  = tf.keras.models.load_model('best_model.keras')
    _, _, _, _, _, _, scaler = preprocess('data/heart_disease_risk.csv')
    return model, scaler

model, scaler = load_model_and_scaler()

# ─────────────────────────────────────────────────────────────
# WHO STATISTICS
# ─────────────────────────────────────────────────────────────
CVD_DEATHS_PER_SEC   = 17_900_000 / (365.25 * 24 * 3600)
HEART_ATK_PER_SEC    = 32_000_000 / (365.25 * 24 * 3600)
INDIA_DEATHS_PER_SEC =  4_770_000 / (365.25 * 24 * 3600)

# ─────────────────────────────────────────────────────────────
# THEME & CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@400;600;700&family=Nunito:wght@300;400;600;700&display=swap');

:root {
    --cream:        #FAFAF8;
    --beige:        #F2EDE4;
    --beige2:       #EAE3D6;
    --red:          #E8524A;
    --red-light:    #FDECEA;
    --green:        #6BAE8E;
    --green-light:  #EAF5F0;
    --text:         #2D3142;
    --muted:        #7A7D8C;
    --border:       #E0D9CE;
    --white:        #FFFFFF;
}

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif !important;
    background-color: var(--cream) !important;
    color: var(--text) !important;
}

h1, h2, h3, h4 { font-family: 'Lora', serif !important; color: var(--text) !important; }

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
section[data-testid="stSidebar"] { display: none !important; }

.card {
    background: var(--white); border: 1px solid var(--border);
    border-radius: 16px; padding: 24px; margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.card-red   { border-left: 4px solid var(--red);   background: var(--red-light); }
.card-green { border-left: 4px solid var(--green); background: var(--green-light); }
.card-beige { border-left: 4px solid var(--beige2); background: var(--beige); }

.source-note { font-size:11px; color:var(--muted); font-style:italic; margin-top:6px; }

.stButton > button {
    background: var(--red) !important; color: white !important;
    border: none !important; border-radius: 10px !important;
    padding: 12px 32px !important; font-size: 16px !important;
    font-weight: 700 !important; font-family: 'Nunito', sans-serif !important;
    width: 100% !important; transition: all 0.2s !important;
    box-shadow: 0 4px 12px rgba(232,82,74,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(232,82,74,0.4) !important;
}

.stSlider > div > div > div { background: var(--red) !important; }
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {
    color: var(--muted) !important;
    background: transparent !important;
    font-size: 12px !important;
}

.streamlit-expanderHeader {
    background: var(--beige) !important; border-radius: 8px !important;
    font-family: 'Nunito', sans-serif !important; font-weight: 600 !important;
    color: var(--text) !important;
}

[data-testid="metric-container"] {
    background: var(--white) !important; border: 1px solid var(--border) !important;
    border-radius: 12px !important; padding: 16px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
}

.tip-card {
    background: var(--white); border-radius: 10px; padding: 16px;
    margin-bottom: 12px; border-left: 4px solid var(--green);
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

.section-divider {
    height: 2px;
    background: linear-gradient(to right, var(--red), var(--beige2), var(--green));
    border: none; margin: 32px 0; border-radius: 2px;
}

.input-label { font-weight: 700; color: var(--text); font-size: 14px; margin-bottom: 4px; }

.warning-banner {
    background: #FFF8E7; border: 1px solid #F4C842;
    border-radius: 10px; padding: 14px 20px; margin-bottom: 24px;
    font-size: 14px; color: #7A6200;
}

.page-title { font-family: 'Lora', serif; font-size: 32px; font-weight: 700; color: var(--text); margin-bottom: 6px; }
.page-subtitle { color: var(--muted); font-size: 16px; margin-bottom: 32px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# TOP NAVIGATION
# ─────────────────────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = 'Dashboard'

pages = ['Dashboard', 'Global Statistics', 'Check Your Risk', 'Heart Diseases', 'Prevention Guide']
icons = ['🏠', '🌍', '❤️', '📚', '🛡️']

st.markdown("""
<div style='background:#FFFFFF; border-bottom:2px solid #E0D9CE; padding:14px 16px;
     display:flex; justify-content:center; align-items:center;
     box-shadow:0 2px 12px rgba(0,0,0,0.06); margin-bottom:24px;'>
    <span style='font-family:Lora,serif; font-size:24px; font-weight:700; color:#E8524A;'>
        ❤️ HeartWise
    </span>
</div>
""", unsafe_allow_html=True)

nav_cols = st.columns(len(pages))
for i, (pg, icon) in enumerate(zip(pages, icons)):
    with nav_cols[i]:
        is_active = st.session_state.page == pg
        label = f"**{icon} {pg}**" if is_active else f"{icon} {pg}"
        if st.button(label, key=f"nav_{pg}", use_container_width=True):
            st.session_state.page = pg
            st.rerun()

st.markdown("<hr class='section-divider' style='margin-top:8px;'>", unsafe_allow_html=True)

page = st.session_state.page

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ═══════════════════════════════════════════════════════════════
if page == 'Dashboard':

    st.markdown("<div class='page-title'>HeartWise Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Real-time cardiovascular disease statistics — based on WHO 2023 estimates</div>", unsafe_allow_html=True)

    st.components.v1.html(f"""
    <script>
        const start = Date.now();
        const CVD = {CVD_DEATHS_PER_SEC};
        const ATK = {HEART_ATK_PER_SEC};
        const IND = {INDIA_DEATHS_PER_SEC};
        function fmt(n) {{ return Math.floor(n).toLocaleString('en-IN'); }}
        function tick() {{
            const s = (Date.now() - start) / 1000;
            const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), ss = Math.floor(s%60);
            document.getElementById('timer').textContent =
                String(h).padStart(2,'0')+':'+String(m).padStart(2,'0')+':'+String(ss).padStart(2,'0');
            document.getElementById('cvd').textContent = fmt(s * CVD);
            document.getElementById('atk').textContent = fmt(s * ATK);
            document.getElementById('ind').textContent = fmt(s * IND);
        }}
        setInterval(tick, 1000); tick();
    </script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Lora:wght@700&family=Nunito:wght@400;600&display=swap');
        * {{ box-sizing:border-box; margin:0; padding:0; }}
        body {{ background:transparent; font-family:'Nunito',sans-serif; }}
        .timer-wrap {{
            text-align:center; background:#FFFFFF; border:1px solid #E0D9CE;
            border-radius:16px; padding:16px; margin-bottom:20px;
            box-shadow:0 2px 8px rgba(0,0,0,0.05);
        }}
        .timer-label {{ color:#7A7D8C; font-size:13px; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px; }}
        .timer-val   {{ color:#E8524A; font-family:'Lora',serif; font-size:36px; font-weight:700; letter-spacing:6px; }}
        .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
        @media(max-width:600px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
        .box {{
            background:#FFFFFF; border:1px solid #E0D9CE; border-radius:16px;
            padding:22px 16px; text-align:center; box-shadow:0 2px 8px rgba(0,0,0,0.04);
        }}
        .box.r {{ border-top:4px solid #E8524A; }}
        .box.g {{ border-top:4px solid #6BAE8E; }}
        .box.b {{ border-top:4px solid #457b9d; }}
        .box.o {{ border-top:4px solid #F4A261; }}
        .num {{ font-family:'Lora',serif; font-size:30px; font-weight:700; line-height:1.1; }}
        .box.r .num {{ color:#E8524A; }}
        .box.g .num {{ color:#6BAE8E; }}
        .box.b .num {{ color:#457b9d; }}
        .box.o .num {{ color:#F4A261; }}
        .lbl {{ font-size:12px; color:#7A7D8C; margin-top:8px; line-height:1.6; }}
    </style>
    <div class="grid">
        <div class="box r"><div class="num" id="cvd">0</div><div class="lbl">Global CVD Deaths<br>since you opened this</div></div>
        <div class="box o"><div class="num" id="atk">0</div><div class="lbl">Heart Attacks<br>since you opened this</div></div>
        <div class="box g"><div class="num" id="ind">0</div><div class="lbl">India CVD Deaths<br>since you opened this</div></div>
        <div class="box b"><div class="num">520M+</div><div class="lbl">People living with<br>cardiovascular disease</div></div>
    </div>
    <div class="timer-wrap" style="margin-top:20px; margin-bottom:0;">
        <div class="timer-label">⏱ Time since you opened HeartWise</div>
        <div class="timer-val" id="timer">00:00:00</div>
    </div>
    """, height=300)

    st.markdown("<p class='source-note'>* WHO 2023: 17.9M global CVD deaths/year · 4.77M India CVD deaths/year · ~32M heart attacks/year globally</p>", unsafe_allow_html=True)
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown("### 📊 Key Global Facts")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Global CVD Deaths/Year",  "17.9 Million",   "31% of all deaths")
    c2.metric("India CVD Deaths/Year",   "4.77 Million",   "#1 cause of death")
    c3.metric("Economic Burden (India)", "₹2.17 Trillion", "Lost productivity")
    c4.metric("Preventable Deaths",      "~80%",           "With lifestyle changes")
    st.markdown("<p class='source-note'>Sources: WHO 2023 · ICMR 2022 · Lancet 2023</p>", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 🇮🇳 India vs Global — CVD Burden")
    compare = pd.DataFrame({
        'Category': ['CVD Death Rate\n(per 100k)', 'Average Age at\nFirst Heart Attack',
                     'Diabetes\nPrevalence (%)', 'Hypertension\nPrevalence (%)'],
        'India':          [272, 53, 11.4, 28.5],
        'Global Average': [239, 63,  9.3, 26.0]
    })
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Bar(name='India',          x=compare['Category'], y=compare['India'],          marker_color='#F4A261', opacity=0.90))
    fig_cmp.add_trace(go.Bar(name='Global Average', x=compare['Category'], y=compare['Global Average'], marker_color='#457b9d', opacity=0.90))
    fig_cmp.update_layout(
        barmode='group', height=350,
        plot_bgcolor='#FAFAF8', paper_bgcolor='#FAFAF8',
        font=dict(color='#2D3142', family='Nunito'),
        legend=dict(bgcolor='#FFFFFF', bordercolor='#E0D9CE'),
        xaxis=dict(gridcolor='#E0D9CE'), yaxis=dict(gridcolor='#E0D9CE'),
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_cmp, use_container_width=True)
    st.markdown("<p class='source-note'>Indians develop heart disease ~10 years earlier than Western populations. Sources: WHO 2023 · ICMR 2022</p>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card card-red' style='text-align:center; margin-top:24px; padding:28px;'>
        <h3 style='font-family:Lora,serif; color:#E8524A; margin-bottom:8px;'>Do you know your heart disease risk?</h3>
        <p style='color:#2D3142; margin:0;'>Click <strong>❤️ Check Your Risk</strong> in the navigation above to find out.</p>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 2 — GLOBAL STATISTICS
# ═══════════════════════════════════════════════════════════════
elif page == 'Global Statistics':

    st.markdown("<div class='page-title'>Global & India Statistics</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Cardiovascular disease burden across the world — WHO 2023 estimates</div>", unsafe_allow_html=True)

    st.markdown("### 🌍 Global CVD Death Rate (per 100,000 population)")
    world_df = pd.DataFrame({
        'country': ['India','China','United States','Russia','Brazil','Germany','United Kingdom',
                    'Japan','Australia','Canada','France','Italy','Spain','Mexico','Indonesia',
                    'Pakistan','Bangladesh','Nigeria','Egypt','Turkey','Iran','Saudi Arabia',
                    'South Africa','Argentina','Ukraine','Poland','Sweden','Norway','Finland'],
        'iso':     ['IND','CHN','USA','RUS','BRA','DEU','GBR','JPN','AUS','CAN','FRA','ITA',
                    'ESP','MEX','IDN','PAK','BGD','NGA','EGY','TUR','IRN','SAU','ZAF','ARG',
                    'UKR','POL','SWE','NOR','FIN'],
        'cvd_rate':[272,261,182,546,198,156,122,86,105,132,98,128,108,145,235,298,312,345,
                    356,267,298,187,315,178,568,287,98,94,108]
    })
    fig_world = px.choropleth(
        world_df, locations='iso', color='cvd_rate', hover_name='country',
        color_continuous_scale=['#EAF5F0','#6BAE8E','#F4A261','#E8524A'],
        labels={'cvd_rate': 'CVD Deaths per 100k'}
    )
    fig_world.update_layout(
        height=420, margin=dict(t=10,b=10,l=0,r=0),
        paper_bgcolor='#FAFAF8',
        font=dict(color='#2D3142', family='Nunito'),
        geo=dict(bgcolor='#F2EDE4', showframe=False, showcoastlines=True,
                 coastlinecolor='#E0D9CE', showland=True, landcolor='#EAE3D6',
                 showocean=True, oceancolor='#FAFAF8'),
        coloraxis_colorbar=dict(
            title=dict(text='CVD Deaths<br>per 100k', font=dict(color='#2D3142')),
            tickfont=dict(color='#2D3142')
        )
    )
    st.plotly_chart(fig_world, use_container_width=True)
    st.markdown("<p class='source-note'>Source: WHO Global Health Estimates 2023. Darker red = higher CVD death rate.</p>", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 🇮🇳 India — CVD Burden by State")
    india_df = pd.DataFrame({
        'State':    ['Punjab','Delhi','Kerala','West Bengal','Telangana','Tamil Nadu',
                     'Andhra Pradesh','Maharashtra','Haryana','Uttar Pradesh','Karnataka',
                     'Gujarat','Rajasthan','Madhya Pradesh','Bihar','Odisha','Assam'],
        'CVD_Rate': [342,334,318,312,278,298,287,276,289,289,265,254,231,245,267,234,298]
    }).sort_values('CVD_Rate', ascending=True)

    fig_india = go.Figure(go.Bar(
        x=india_df['CVD_Rate'], y=india_df['State'], orientation='h',
        marker=dict(
            color=india_df['CVD_Rate'],
            colorscale=[[0,'#EAF5F0'],[0.5,'#F4A261'],[1,'#E8524A']],
            showscale=True,
            colorbar=dict(
                title=dict(text='CVD Rate<br>per 100k', font=dict(color='#2D3142')),
                tickfont=dict(color='#2D3142')
            )
        )
    ))
    fig_india.update_layout(
        height=520, plot_bgcolor='#FAFAF8', paper_bgcolor='#FAFAF8',
        font=dict(color='#2D3142', family='Nunito'),
        xaxis=dict(title='CVD Deaths per 100,000 population', gridcolor='#E0D9CE'),
        yaxis=dict(gridcolor='#E0D9CE'),
        margin=dict(t=20, b=20, l=150)
    )
    st.plotly_chart(fig_india, use_container_width=True)
    st.markdown("<p class='source-note'>Source: ICMR India State-Level Disease Burden Initiative 2022.</p>", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 📊 Top 10 Risk Factors for CVD Globally")
    rf_df = pd.DataFrame({
        'Risk Factor': ['High Blood Pressure','Unhealthy Diet','High Cholesterol','Diabetes',
                        'Obesity','Smoking','Air Pollution','Physical Inactivity','Alcohol','Stress'],
        'Contribution': [19.2,10.5,7.7,9.8,8.4,12.1,8.3,6.0,4.2,3.8]
    }).sort_values('Contribution', ascending=True)
    fig_rf = go.Figure(go.Bar(
        x=rf_df['Contribution'], y=rf_df['Risk Factor'],
        orientation='h', marker_color='#E8524A', opacity=0.8
    ))
    fig_rf.update_layout(
        height=380, plot_bgcolor='#FAFAF8', paper_bgcolor='#FAFAF8',
        font=dict(color='#2D3142', family='Nunito'),
        xaxis=dict(title='% Contribution to CVD Deaths', gridcolor='#E0D9CE'),
        yaxis=dict(gridcolor='#E0D9CE'),
        margin=dict(t=20, b=20, l=160)
    )
    st.plotly_chart(fig_rf, use_container_width=True)
    st.markdown("<p class='source-note'>Source: Global Burden of Disease Study 2023, Lancet.</p>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 3 — CHECK YOUR RISK
# ═══════════════════════════════════════════════════════════════
elif page == 'Check Your Risk':

    st.markdown("<div class='page-title'>❤️ Check Your Heart Disease Risk</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Fill in all your health parameters below. Our AI model uses all 13 values to calculate your personalised risk score.</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='warning-banner'>
        ⚠️ <strong>Important:</strong> This tool is for screening and educational purposes only.
        It does not replace professional medical advice. Please consult a qualified cardiologist for diagnosis and treatment.
    </div>
    """, unsafe_allow_html=True)

    info = {
        'AGE':              ('30–50: Lower risk  |  50–65: Moderate  |  65+: Higher risk',
                             'Age is the most significant non-modifiable risk factor.',
                             'Older age is associated with arterial stiffness and plaque buildup.'),
        'GENDER':           ('Men are at higher risk before 55. After menopause, women\'s risk equals men\'s.',
                             'Estrogen provides some cardiac protection for women until menopause.',
                             'Men develop heart disease ~10 years earlier than women on average.'),
        'CHEST_PAIN':       ('Type 0: No pain  |  Type 4: Classic cardiac angina (most concerning)',
                             'Describes the nature and severity of chest discomfort during clinical assessment.',
                             'Higher type indicates more typical cardiac symptoms and higher coronary artery disease risk.'),
        'RESTING_BP':       ('Normal: <120 mmHg  |  Elevated: 120–129  |  High: ≥130 mmHg',
                             'Blood pressure in your arteries when your heart is at rest.',
                             'Hypertension forces the heart to work harder, increasing disease risk.'),
        'SERUM_CHOLESTROL': ('Desirable: <200 mg/dL  |  Borderline: 200–239  |  High: ≥240 mg/dL',
                             'Total cholesterol — includes both HDL (good) and LDL (bad) cholesterol.',
                             'High cholesterol contributes to plaque buildup in arteries.'),
        'TRI_GLYCERIDE':    ('Normal: <150  |  Borderline: 150–199  |  High: 200–499  |  Very High: ≥500 mg/dL',
                             'A type of fat in your blood converted from excess calories.',
                             '⭐ STRONGEST predictor in our model. High triglycerides strongly correlate with heart disease.'),
        'LDL':              ('Optimal: <100  |  Near optimal: 100–129  |  Borderline: 130–159  |  High: ≥160 mg/dL',
                             '"Bad" cholesterol that deposits in arterial walls causing plaque.',
                             '⭐ 2nd strongest predictor. High LDL directly causes coronary artery disease.'),
        'HDL':              ('Low/Risk: <40  |  Normal: 40–59  |  Protective: ≥60 mg/dL',
                             '"Good" cholesterol that carries cholesterol from arteries back to the liver.',
                             '✅ PROTECTIVE — higher HDL = LOWER risk. Negatively correlated with disease.'),
        'FBS':              ('Normal: <120 mg/dL  |  High: ≥120 mg/dL',
                             'Blood glucose after ≥8 hours without eating — indicates diabetes.',
                             'High blood sugar damages blood vessels and nerves controlling the heart.'),
        'RESTING_ECG':      ('Normal (0): optimal  |  Any abnormality (1 or 2): medical evaluation needed',
                             'Records electrical activity of the heart at rest.',
                             'ECG abnormalities indicate underlying heart problems and increased risk.'),
        'MAX_HEART_RATE':   ('Target = 220 − age. Achieving >85% of target during exercise is good.',
                             'Highest heart rate during exercise stress testing — indicates cardiovascular fitness.',
                             '✅ Higher max HR = LOWER risk. Better fitness means a stronger, healthier heart.'),
        'ECHO':             ('Normal (0): No issues  |  Abnormal (1): Further evaluation required',
                             'Ultrasound imaging assessing heart structure, wall motion, and ejection fraction.',
                             'Abnormal findings indicate structural heart disease.'),
        'TMT':              ('Negative (0): Reassuring  |  Positive (1): Possible ischemia',
                             'Treadmill Test measures how the heart responds to physical exertion.',
                             'Positive TMT suggests reduced blood flow during exertion — sign of coronary artery disease.')
    }

    # SECTION 1 — DEMOGRAPHICS
    st.markdown("### 👤 Demographics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='input-label'>Age (years)</div>", unsafe_allow_html=True)
        age = st.slider("age_s", 30, 79, 50, label_visibility="collapsed")
        with st.expander("ℹ️ About Age"):
            st.markdown(f"**Range:** {info['AGE'][0]}")
            st.markdown(f"**What it is:** {info['AGE'][1]}")
            st.markdown(f"**Risk relation:** {info['AGE'][2]}")
    with col2:
        st.markdown("<div class='input-label'>Gender</div>", unsafe_allow_html=True)
        gender_str = st.selectbox("gender_s", ["Male", "Female"], label_visibility="collapsed")
        gender = 1 if gender_str == "Male" else 0
        with st.expander("ℹ️ About Gender"):
            st.markdown(f"**Note:** {info['GENDER'][0]}")
            st.markdown(f"**What it is:** {info['GENDER'][1]}")
            st.markdown(f"**Risk relation:** {info['GENDER'][2]}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # SECTION 2 — VITAL SIGNS
    st.markdown("### 💊 Vital Signs")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='input-label'>Chest Pain Type</div>", unsafe_allow_html=True)
        cp_str = st.selectbox("cp_s", ["0 — No chest pain","1 — Atypical angina","2 — Non-anginal pain","3 — Asymptomatic","4 — Typical angina (classic cardiac)"], label_visibility="collapsed")
        chest_pain = int(cp_str[0])
        with st.expander("ℹ️ About Chest Pain"):
            st.markdown(f"**Range:** {info['CHEST_PAIN'][0]}")
            st.markdown(f"**What it is:** {info['CHEST_PAIN'][1]}")
            st.markdown(f"**Risk relation:** {info['CHEST_PAIN'][2]}")
    with col2:
        st.markdown("<div class='input-label'>Resting Blood Pressure (mmHg)</div>", unsafe_allow_html=True)
        resting_bp = st.slider("bp_s", 90, 179, 120, label_visibility="collapsed")
        with st.expander("ℹ️ About Resting BP"):
            st.markdown(f"**Range:** {info['RESTING_BP'][0]}")
            st.markdown(f"**What it is:** {info['RESTING_BP'][1]}")
            st.markdown(f"**Risk relation:** {info['RESTING_BP'][2]}")
    with col3:
        st.markdown("<div class='input-label'>Maximum Heart Rate Achieved (bpm)</div>", unsafe_allow_html=True)
        max_hr = st.slider("hr_s", 80, 199, 150, label_visibility="collapsed")
        with st.expander("ℹ️ About Max Heart Rate"):
            st.markdown(f"**Range:** {info['MAX_HEART_RATE'][0]}")
            st.markdown(f"**What it is:** {info['MAX_HEART_RATE'][1]}")
            st.markdown(f"**Risk relation:** {info['MAX_HEART_RATE'][2]}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # SECTION 3 — BLOOD TESTS
    st.markdown("### 🩸 Blood Test Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='input-label'>Serum Cholesterol (mg/dL)</div>", unsafe_allow_html=True)
        cholesterol = st.slider("chol_s", 150, 349, 200, label_visibility="collapsed")
        with st.expander("ℹ️ About Cholesterol"):
            st.markdown(f"**Range:** {info['SERUM_CHOLESTROL'][0]}")
            st.markdown(f"**What it is:** {info['SERUM_CHOLESTROL'][1]}")
            st.markdown(f"**Risk relation:** {info['SERUM_CHOLESTROL'][2]}")
        st.markdown("<div class='input-label' style='margin-top:16px;'>Triglycerides (mg/dL)</div>", unsafe_allow_html=True)
        triglyceride = st.slider("trig_s", 50, 499, 150, label_visibility="collapsed")
        with st.expander("ℹ️ About Triglycerides"):
            st.markdown(f"**Range:** {info['TRI_GLYCERIDE'][0]}")
            st.markdown(f"**What it is:** {info['TRI_GLYCERIDE'][1]}")
            st.markdown(f"**Risk relation:** {info['TRI_GLYCERIDE'][2]}")
    with col2:
        st.markdown("<div class='input-label'>LDL — 'Bad' Cholesterol (mg/dL)</div>", unsafe_allow_html=True)
        ldl = st.slider("ldl_s", 50, 249, 100, label_visibility="collapsed")
        with st.expander("ℹ️ About LDL"):
            st.markdown(f"**Range:** {info['LDL'][0]}")
            st.markdown(f"**What it is:** {info['LDL'][1]}")
            st.markdown(f"**Risk relation:** {info['LDL'][2]}")
        st.markdown("<div class='input-label' style='margin-top:16px;'>HDL — 'Good' Cholesterol (mg/dL)</div>", unsafe_allow_html=True)
        hdl = st.slider("hdl_s", 20, 79, 50, label_visibility="collapsed")
        with st.expander("ℹ️ About HDL"):
            st.markdown(f"**Range:** {info['HDL'][0]}")
            st.markdown(f"**What it is:** {info['HDL'][1]}")
            st.markdown(f"**Risk relation:** {info['HDL'][2]}")
    with col3:
        st.markdown("<div class='input-label'>Fasting Blood Sugar</div>", unsafe_allow_html=True)
        fbs_str = st.selectbox("fbs_s", ["Normal (< 120 mg/dL)", "High (≥ 120 mg/dL)"], label_visibility="collapsed")
        fbs = 0 if "Normal" in fbs_str else 1
        with st.expander("ℹ️ About Fasting Blood Sugar"):
            st.markdown(f"**Range:** {info['FBS'][0]}")
            st.markdown(f"**What it is:** {info['FBS'][1]}")
            st.markdown(f"**Risk relation:** {info['FBS'][2]}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # SECTION 4 — DIAGNOSTIC TESTS
    st.markdown("### 🏥 Diagnostic Test Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='input-label'>Resting ECG</div>", unsafe_allow_html=True)
        ecg_str = st.selectbox("ecg_s", ["0 — Normal","1 — ST-T wave abnormality","2 — Left ventricular hypertrophy"], label_visibility="collapsed")
        resting_ecg = int(ecg_str[0])
        with st.expander("ℹ️ About Resting ECG"):
            st.markdown(f"**Range:** {info['RESTING_ECG'][0]}")
            st.markdown(f"**What it is:** {info['RESTING_ECG'][1]}")
            st.markdown(f"**Risk relation:** {info['RESTING_ECG'][2]}")
    with col2:
        st.markdown("<div class='input-label'>Echocardiogram (ECHO)</div>", unsafe_allow_html=True)
        echo_str = st.selectbox("echo_s", ["Normal", "Abnormal"], label_visibility="collapsed")
        echo = 0 if echo_str == "Normal" else 1
        with st.expander("ℹ️ About ECHO"):
            st.markdown(f"**Range:** {info['ECHO'][0]}")
            st.markdown(f"**What it is:** {info['ECHO'][1]}")
            st.markdown(f"**Risk relation:** {info['ECHO'][2]}")
    with col3:
        st.markdown("<div class='input-label'>Treadmill Test (TMT)</div>", unsafe_allow_html=True)
        tmt_str = st.selectbox("tmt_s", ["Negative (Normal)", "Positive (Abnormal)"], label_visibility="collapsed")
        tmt = 0 if "Negative" in tmt_str else 1
        with st.expander("ℹ️ About TMT"):
            st.markdown(f"**Range:** {info['TMT'][0]}")
            st.markdown(f"**What it is:** {info['TMT'][1]}")
            st.markdown(f"**Risk relation:** {info['TMT'][2]}")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Calculate My Heart Disease Risk"):
        features        = [age, gender, chest_pain, resting_bp, cholesterol,
                           triglyceride, ldl, hdl, fbs, resting_ecg, max_hr, echo, tmt]
        features_scaled = scaler.transform([features])
        prediction      = model.predict(features_scaled, verbose=0)
        risk            = float(prediction[0][0]) * 100

        if risk < 33:
            cat, color, emoji, bg = "Low Risk",      "#6BAE8E", "✅", "#EAF5F0"
            msg = "Your risk appears low. Maintain your healthy lifestyle and schedule regular annual checkups."
        elif risk < 66:
            cat, color, emoji, bg = "Moderate Risk", "#F4A261", "⚠️", "#FFF4EC"
            msg = "Your risk is moderate. Consider lifestyle changes and consult your doctor in the next few weeks."
        else:
            cat, color, emoji, bg = "High Risk",     "#E8524A", "🚨", "#FDECEA"
            msg = "Your risk is elevated. Please consult a cardiologist as soon as possible."

        st.markdown("<br><h2 style='text-align:center;'>Your Results</h2>", unsafe_allow_html=True)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk,
            number={'suffix': '%', 'font': {'size': 52, 'color': color, 'family': 'Lora'}},
            title={'text': f"{emoji} {cat}", 'font': {'size': 22, 'color': color, 'family': 'Lora'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#7A7D8C', 'tickfont': {'color': '#7A7D8C'}},
                'bar': {'color': color, 'thickness': 0.3},
                'bgcolor': '#F2EDE4', 'borderwidth': 2, 'bordercolor': '#E0D9CE',
                'steps': [
                    {'range': [0, 33],   'color': '#EAF5F0'},
                    {'range': [33, 66],  'color': '#FFF4EC'},
                    {'range': [66, 100], 'color': '#FDECEA'}
                ],
                'threshold': {'line': {'color': color, 'width': 4}, 'thickness': 0.8, 'value': risk}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='#FAFAF8', height=350,
            font={'color': '#2D3142', 'family': 'Nunito'},
            margin=dict(t=40, b=20, l=60, r=60)
        )
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown(f"""
        <div class='card' style='border-left:4px solid {color}; background:{bg}; text-align:center;'>
            <h3 style='color:{color}; font-family:Lora,serif;'>{emoji} {cat}: {risk:.1f}%</h3>
            <p style='color:#2D3142; font-size:16px; margin:0;'>{msg}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h4>📊 Your Parameters at a Glance</h4>", unsafe_allow_html=True)
        max_hr_target = int((220 - age) * 0.85)
        status_df = pd.DataFrame({
            'Parameter':    ['Triglycerides', 'LDL Cholesterol', 'Serum Cholesterol', 'Resting BP', 'HDL Cholesterol', 'Max Heart Rate'],
            'Your Value':   [f"{triglyceride} mg/dL", f"{ldl} mg/dL", f"{cholesterol} mg/dL", f"{resting_bp} mmHg", f"{hdl} mg/dL", f"{max_hr} bpm"],
            'Normal Range': ['< 150 mg/dL', '< 100 mg/dL', '< 200 mg/dL', '< 120 mmHg', '> 60 mg/dL', f'> {max_hr_target} bpm'],
            'Status':       [
                '✅ Normal'     if triglyceride < 150 else ('⚠️ Borderline' if triglyceride < 200 else '🚨 High'),
                '✅ Optimal'    if ldl < 100  else ('⚠️ Borderline' if ldl < 160 else '🚨 High'),
                '✅ Desirable'  if cholesterol < 200 else ('⚠️ Borderline' if cholesterol < 240 else '🚨 High'),
                '✅ Normal'     if resting_bp < 120 else ('⚠️ Elevated' if resting_bp < 130 else '🚨 High'),
                '✅ Protective' if hdl >= 60 else ('⚠️ Low' if hdl >= 40 else '🚨 Very Low'),
                '✅ Good'       if max_hr >= max_hr_target else '⚠️ Below Target'
            ]
        })
        st.dataframe(status_df, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div class='card card-green' style='margin-top:16px;'>
            <strong>📋 Recommended Next Steps:</strong><br><br>
            1. Share these results with your doctor or cardiologist<br>
            2. Visit the <strong>🛡️ Prevention Guide</strong> for actionable lifestyle changes<br>
            3. Get regular blood tests to monitor your parameters over time<br>
            4. If you experience chest pain, breathlessness, or dizziness — seek immediate medical attention
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 4 — HEART DISEASES
# ═══════════════════════════════════════════════════════════════
elif page == 'Heart Diseases':

    st.markdown("<div class='page-title'>📚 Understanding Heart Diseases</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Comprehensive guide to the most common cardiovascular conditions</div>", unsafe_allow_html=True)

    diseases = [
        ("🫀", "Coronary Artery Disease (CAD)", "Most common — affects 126 million globally",
         "CAD occurs when coronary arteries narrow due to plaque buildup (atherosclerosis), reducing blood flow to the heart.",
         ["Chest pain or pressure (angina)", "Shortness of breath", "Heart attack", "Fatigue during exertion"],
         ["High cholesterol", "High blood pressure", "Smoking", "Diabetes", "Obesity"],
         "Lifestyle changes, statins, beta-blockers, angioplasty, or bypass surgery."),
        ("⚡", "Heart Attack (Myocardial Infarction)", "~32 million occur globally each year",
         "A coronary artery becomes completely blocked, cutting off blood supply. Heart tissue begins to die without immediate treatment.",
         ["Severe chest pain or pressure", "Pain radiating to arm, jaw, or back", "Sweating and nausea", "Sudden dizziness"],
         ["Previous CAD", "High blood pressure", "High cholesterol", "Smoking", "Family history"],
         "Emergency angioplasty, clot-busting drugs, or bypass surgery. Every minute counts — call 112 immediately."),
        ("💔", "Heart Failure", "Affects 64 million people worldwide",
         "The heart doesn't pump efficiently enough. It doesn't mean the heart stopped — it means it can't meet the body's demands.",
         ["Shortness of breath", "Swelling in legs and ankles", "Persistent fatigue", "Persistent cough"],
         ["Previous heart attack", "High blood pressure", "Coronary artery disease", "Diabetes"],
         "ACE inhibitors, diuretics, beta-blockers, implantable devices, or heart transplant in severe cases."),
        ("〰️", "Arrhythmia", "Affects over 50 million people globally",
         "Irregular heartbeat — too fast, too slow, or irregular rhythm. Atrial fibrillation (AFib) is the most common serious form.",
         ["Palpitations", "Irregular heartbeat", "Dizziness", "Shortness of breath"],
         ["Heart disease", "High blood pressure", "Thyroid problems", "Alcohol use"],
         "Medications, cardioversion, catheter ablation, pacemaker, or defibrillator implantation."),
        ("🧠", "Stroke", "13 million new strokes each year globally",
         "Caused by a blocked or burst blood vessel in the brain. Second leading cause of death globally — often linked to heart conditions.",
         ["Face drooping", "Arm weakness", "Slurred speech", "Sudden severe headache"],
         ["Atrial fibrillation", "High blood pressure", "High cholesterol", "Diabetes", "Smoking"],
         "Emergency clot-busting drugs within 4.5 hours, mechanical thrombectomy, rehabilitation."),
        ("📈", "Hypertensive Heart Disease", "Linked to 1.28 billion people with hypertension",
         "Long-standing high blood pressure causes the heart muscle to thicken and eventually weaken — a leading cause of heart failure.",
         ["Often no symptoms initially", "Shortness of breath", "Chest pain", "Irregular heartbeat"],
         ["Chronic hypertension", "Obesity", "High salt diet", "Physical inactivity"],
         "Blood pressure medications, dietary changes, lifestyle modifications, regular monitoring.")
    ]

    for i in range(0, len(diseases), 2):
        c1, c2 = st.columns(2)
        for col, idx in zip([c1, c2], [i, i+1]):
            if idx < len(diseases):
                icon, name, prev, desc, symp, risk_f, treat = diseases[idx]
                with col:
                    with st.expander(f"{icon}  {name} — {prev}"):
                        st.markdown(f"**What it is:** {desc}")
                        st.markdown("**Key Symptoms:**")
                        for s in symp: st.markdown(f"- {s}")
                        st.markdown("**Risk Factors:**")
                        for r in risk_f: st.markdown(f"- {r}")
                        st.markdown(f"**Treatment:** {treat}")

    st.markdown("""
    <div class='card card-red' style='margin-top:24px;'>
        <h3 style='color:#E8524A; font-family:Lora,serif;'>🚨 Emergency Warning Signs — Call 112 Immediately</h3>
        <ul>
            <li>Crushing chest pain or pressure lasting more than 5 minutes</li>
            <li>Pain spreading to arm, jaw, neck, or back</li>
            <li>Sudden severe shortness of breath</li>
            <li>Face drooping, arm weakness, or speech difficulty (FAST test for stroke)</li>
            <li>Sudden loss of consciousness or severe dizziness</li>
        </ul>
        <p style='color:#E8524A; font-weight:700; margin:8px 0 0;'>
            India Emergency: 112 &nbsp;|&nbsp; Cardiac Emergency Helpline: 1066
        </p>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 5 — PREVENTION GUIDE
# ═══════════════════════════════════════════════════════════════
elif page == 'Prevention Guide':

    st.markdown("<div class='page-title'>🛡️ Heart Disease Prevention Guide</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Up to 80% of heart disease deaths are preventable with the right lifestyle choices</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        fig_pie = go.Figure(go.Pie(
            labels=['Modifiable (80%)', 'Non-Modifiable (20%)'],
            values=[80, 20], hole=0.5,
            marker=dict(colors=['#E8524A', '#6BAE8E']),
            textfont=dict(color='white', size=14)
        ))
        fig_pie.update_layout(
            height=300, paper_bgcolor='#FAFAF8',
            font=dict(color='#2D3142', family='Nunito'),
            legend=dict(bgcolor='#FFFFFF', bordercolor='#E0D9CE', font=dict(color='#2D3142')),
            annotations=[dict(text='Risk<br>Factors', x=0.5, y=0.5, font_size=16, showarrow=False, font_color='#2D3142')],
            margin=dict(t=20, b=20)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown("""
        <div class='card card-red' style='margin-top:12px;'>
            <h4 style='color:#E8524A;'>🔴 Non-Modifiable (20%)</h4>
            <p>Cannot be changed, but knowing them helps you stay vigilant:</p>
            <ul>
                <li>Age — risk increases with age</li>
                <li>Family history of heart disease</li>
                <li>Biological sex</li>
                <li>Genetic conditions</li>
            </ul>
        </div>
        <div class='card card-green' style='margin-top:12px;'>
            <h4 style='color:#6BAE8E;'>🟢 Modifiable (80%) — You Can Control These!</h4>
            <ul>
                <li>High blood pressure and cholesterol</li>
                <li>Smoking and alcohol</li>
                <li>Physical inactivity and unhealthy diet</li>
                <li>Stress, poor sleep, and unmanaged diabetes</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 🌱 Evidence-Based Prevention Strategies")

    sections = [
        ("🥗 Healthy Diet", "#6BAE8E", [
            ("Reduce saturated fats", "Limit red meat, full-fat dairy, and fried foods. Replace with olive oil and avocados."),
            ("Increase omega-3 fatty acids", "Eat fatty fish twice a week. Walnuts and flaxseeds are good plant-based sources."),
            ("Eat more fiber", "Fruits, vegetables, whole grains, and legumes reduce cholesterol and blood pressure."),
            ("Reduce sodium", "Limit salt to <5g/day. Processed foods contain high levels of hidden sodium."),
            ("Follow Mediterranean diet", "Associated with 30% reduced risk of cardiovascular events in clinical trials.")
        ]),
        ("🏃 Regular Exercise", "#457b9d", [
            ("150 min moderate exercise per week", "Brisk walking, cycling, or swimming. Split into 30 min × 5 days."),
            ("Strength training twice a week", "Improves insulin sensitivity and helps maintain a healthy weight."),
            ("Break up sitting time", "Take breaks every 30 minutes. Even light walking reduces CVD risk significantly."),
        ]),
        ("😴 Sleep & Stress Management", "#F4A261", [
            ("Sleep 7–9 hours per night", "Poor sleep is linked to hypertension, obesity, and increased CVD risk."),
            ("Manage chronic stress", "Mindfulness, yoga, or meditation. Chronic stress raises cortisol and blood pressure."),
            ("Treat sleep apnea", "Untreated sleep apnea significantly increases cardiovascular risk."),
        ]),
        ("🚭 Avoid Harmful Habits", "#E8524A", [
            ("Quit smoking immediately", "Smoking causes 12% of all CVD deaths. Risk drops 50% within 1 year of quitting."),
            ("Limit alcohol", "Heavy drinking raises blood pressure and causes arrhythmias. Max 1–2 drinks/day."),
            ("Avoid ultra-processed foods", "Associated with 12% increased CVD risk per 10% increase in diet proportion."),
        ]),
        ("🩺 Regular Medical Monitoring", "#7A7D8C", [
            ("Check blood pressure regularly", "Target: <120/80 mmHg. Home monitoring recommended if you have hypertension."),
            ("Cholesterol test every 5 years", "More frequently if at risk. Target LDL <100, HDL >60 mg/dL."),
            ("Screen for diabetes", "HbA1c test every 3 years after age 45, or earlier if overweight."),
            ("Annual health checkup", "Early detection is the single most effective form of prevention."),
        ])
    ]

    for cat, color, tips in sections:
        st.markdown(f"#### {cat}")
        for title, body in tips:
            st.markdown(f"""
            <div class='tip-card' style='border-left-color:{color};'>
                <strong style='color:{color};'>{title}</strong><br>
                <span style='color:#2D3142;'>{body}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card' style='border:2px solid #6BAE8E; background:#EAF5F0; text-align:center; padding:36px;'>
        <h2 style='font-family:Lora,serif; color:#6BAE8E; margin-bottom:12px;'>Your Heart. Your Choice. ❤️</h2>
        <p style='color:#2D3142; font-size:16px; max-width:600px; margin:0 auto;'>
            Heart disease doesn't have to be your destiny. Small, consistent changes
            can dramatically reduce your risk. Start today — your heart has been working
            for you every second of your life. Give it the care it deserves.
        </p>
        <br>
        <p style='color:#7A7D8C; font-size:13px; margin:0;'>
            HeartWise is an AI-powered screening tool. For personalised medical advice,
            always consult a qualified cardiologist. 🩺
        </p>
    </div>
    """, unsafe_allow_html=True)