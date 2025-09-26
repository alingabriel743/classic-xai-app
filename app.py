import streamlit as st
import pandas as pd
import numpy as np
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# configurare pagina
st.set_page_config(page_title="XAI cu SHAP si LIME", layout="wide", page_icon="🧠")

# Load custom CSS
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css('style.css')

st.title("🧠 eXplainable AI în clasificare: SHAP și LIME")
st.markdown("---")

# incarcare date si model
@st.cache_resource
def load_data():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    class_names = data.target_names
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = RandomForestClassifier().fit(X_train, y_train)
    return X_train, X_test, y_train, y_test, model, class_names

X_train, X_test, y_train, y_test, model, class_names = load_data()

# selectie observatie
st.header("🔍 1. Selecție observație")
st.markdown("Selectează o observație din setul de test pentru a analiza predicțiile modelului.")

idx = st.slider("Selectează indexul observației", 0, len(X_test) - 1, 0)
observation = X_test.iloc[idx]

col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📊 Valori observație")
    st.dataframe(observation.to_frame(), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    obs_df = observation.to_frame().T
    proba = model.predict_proba(obs_df)[0]
    pred_class = np.argmax(proba)
    
    st.subheader("🎯 Predicție model")
    st.metric("Clasa prezisă", f"{class_names[pred_class]} ({pred_class})")
    
    st.subheader("📈 Probabilități")
    for i, p in enumerate(proba):
        color = "#00b894" if i == pred_class else "#74b9ff"
        st.markdown(f'<div class="probability-display" style="background: linear-gradient(135deg, {color}, {color}aa);">'
                   f'<strong>{class_names[i]}:</strong> {p:.3f} ({p*100:.1f}%)</div>', 
                   unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# SHAP
st.markdown("---")
st.header("📊 2. Explicații SHAP")
st.markdown("SHAP (SHapley Additive exPlanations) oferă explicații pentru predicțiile modelului bazate pe teoria jocurilor.")

explainer = shap.Explainer(model.predict_proba, X_train)
shap_values = explainer(X_test.iloc[:100])

st.markdown('<div class="custom-card">', unsafe_allow_html=True)
shap_plot_type = st.selectbox("🎨 Tip grafic SHAP", ["bar", "summary", "waterfall"])
st.markdown('</div>', unsafe_allow_html=True)

if shap_plot_type == "bar":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📈 Importanța globală (medie absolută) - clasa pozitivă")
    st.markdown("Acest grafic arată importanța medie a fiecărei caracteristici pentru predicțiile modelului.")
    
    mean_abs_shap = np.abs(shap_values.values[:, :, 1]).mean(axis=0)
    sorted_idx = np.argsort(mean_abs_shap)
    features_sorted = X_train.columns[sorted_idx]
    values_sorted = mean_abs_shap[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(features_sorted, values_sorted, color='#667eea')
    ax.set_xlabel("SHAP value (medie absolută)", fontsize=12, fontweight='bold')
    ax.set_title("Importanța globală a caracteristicilor (SHAP)", fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

elif shap_plot_type == "summary":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("🎯 Distribuția valorilor SHAP - summary plot")
    st.markdown("Acest grafic arată distribuția valorilor SHAP pentru toate caracteristicile și observațiile.")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values[:, :, 1], features=X_test.iloc[:100], show=False)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

elif shap_plot_type == "waterfall":
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("🌊 SHAP waterfall pentru observația selectată")
    st.markdown(f"Acest grafic arată cum fiecare caracteristică contribuie la predicția pentru observația #{idx}.")
    
    obs_df = observation.to_frame().T
    shap_obs = explainer(obs_df)

    shap_single = shap.Explanation(
        values=shap_obs.values[0][:, 1],
        base_values=shap_obs.base_values[0][1],
        data=shap_obs.data[0],
        feature_names=shap_obs.feature_names
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    shap.plots.waterfall(shap_single, show=False)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# LIME
st.markdown("---")
st.header("🍋 3. Explicație LIME")
st.markdown("LIME (Local Interpretable Model-agnostic Explanations) oferă explicații locale pentru predicțiile individuale.")

st.markdown('<div class="custom-card">', unsafe_allow_html=True)
lime_display_mode = st.radio("🎨 Afișare explicație LIME", ["HTML", "Tabel simplu"])
st.markdown('</div>', unsafe_allow_html=True)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns.tolist(),
    class_names=list(class_names),
    mode='classification'
)

lime_exp = lime_explainer.explain_instance(
    data_row=observation.values,
    predict_fn=model.predict_proba
)

if lime_display_mode == "HTML":
    st.markdown('<div class="lime-explanation">', unsafe_allow_html=True)
    st.subheader("📋 Explicație LIME interactivă")
    st.markdown(f"Explicația LIME pentru observația #{idx} - vizualizare completă cu grafice interactive.")
    lime_html = lime_exp.as_html()
    st.components.v1.html(lime_html, height=800)
    st.markdown('</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("📊 Tabel explicație LIME")
    st.markdown(f"Contribuțiile caracteristicilor pentru observația #{idx} în format tabelar.")
    
    lime_df = pd.DataFrame(lime_exp.as_list(), columns=["Caracteristică", "Contribuție"])
    lime_df['Contribuție'] = lime_df['Contribuție'].round(4)
    lime_df['Impact'] = lime_df['Contribuție'].apply(lambda x: "Pozitiv ⬆️" if x > 0 else "Negativ ⬇️")
    
    # Color code the dataframe
    def color_contribution(val):
        if isinstance(val, (int, float)):
            color = 'background-color: #d4edda' if val > 0 else 'background-color: #f8d7da'
            return color
        return ''
    
    styled_df = lime_df.style.applymap(color_contribution, subset=['Contribuție'])
    st.dataframe(styled_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Add footer with information
st.markdown("---")
st.markdown('<div class="custom-card">', unsafe_allow_html=True)
st.markdown("### ℹ️ Informații despre aplicație")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**📊 Dataset:**")
    st.markdown("- Breast Cancer Wisconsin")
    st.markdown("- 30 de caracteristici")
    st.markdown("- Clasificare binară")

with col2:
    st.markdown("**🤖 Model:**")
    st.markdown("- Random Forest Classifier")
    st.markdown("- Antrenat pe 75% din date")
    st.markdown("- Testat pe 25% din date")

with col3:
    st.markdown("**🔍 Metode XAI:**")
    st.markdown("- **SHAP:** Explicații globale și locale")
    st.markdown("- **LIME:** Explicații locale interpretabile")
    st.markdown("- **Vizualizări:** Interactive și statice")

st.markdown('</div>', unsafe_allow_html=True)
