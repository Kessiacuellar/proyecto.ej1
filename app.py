import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Simulación CAE - Emergencias", layout="wide")

# --- FUNCIONES DE CÁLCULO ANALÍTICO (M/M/1) ---
def calcular_metricas_teoricas(lam, mu, t_umbral, n_prob):
    """Calcula las métricas de estado estable para una cola M/M/1."""
    if lam >= mu:
        return None
    
    rho = lam / mu
    p0 = 1 - rho
    l_q = (rho**2) / (1 - rho)
    l = rho / (1 - rho)
    w_q = l_q / lam
    w = 1 / (mu - lam)
    
    # Probabilidad de n >= 4 llamadas: P(n >= k) = rho^k
    p_n_ge_4 = rho**4
    
    # Probabilidad de esperar más de t_umbral (en minutos)
    # Wq(t) = P(Wq > t) = rho * exp(-mu(1-rho)t)
    # Convertimos t_umbral a horas ya que lam/mu están en horas
    t_h = t_umbral / 60
    p_wait_gt_t = rho * np.exp(-mu * (1 - rho) * t_h)
    
    return {
        "Utilización (ρ)": rho,
        "P0 (Sistema vacío)": p0,
        "Lq (Cola)": l_q,
        "L (Sistema)": l,
        "Wq (Espera cola - min)": w_q * 60,
        "W (Total sistema - min)": w * 60,
        "P(n >= 4)": p_n_ge_4,
        f"P(Wq > {t_umbral} min)": p_wait_gt_t
    }

# --- SIMULACIÓN DE EVENTOS DISCRETOS ---
def simular_cae(lam, mu, n_pedidos=1000, seed=42):
    """Simulación Monte Carlo de la operación del centro."""
    np.random.seed(seed)
    
    # Tiempos entre llegadas (Exponencial)
    t_entre_llegadas = np.random.exponential(1/lam, n_pedidos)
    instante_llegada = np.cumsum(t_entre_llegadas)
    
    # Tiempos de servicio (Exponencial)
    t_servicio = np.random.exponential(1/mu, n_pedidos)
    
    inicio_servicio = np.zeros(n_pedidos)
    fin_servicio = np.zeros(n_pedidos)
    espera_cola = np.zeros(n_pedidos)
    
    for i in range(n_pedidos):
        if i == 0:
            inicio_servicio[i] = instante_llegada[i]
        else:
            inicio_servicio[i] = max(instante_llegada[i], fin_servicio[i-1])
            
        espera_cola[i] = inicio_servicio[i] - instante_llegada[i]
        fin_servicio[i] = inicio_servicio[i] + t_servicio[i]
        
    tiempo_total = fin_servicio - instante_llegada
    
    return pd.DataFrame({
        "Llegada": instante_llegada,
        "Espera_Cola_Min": espera_cola * 60,
        "Tiempo_Total_Min": tiempo_total * 60
    })

# --- INTERFAZ STREAMLIT ---
st.title("🚑 Centro de Atención de Emergencias Médicas")
st.markdown("### Análisis de Capacidad Operativa y Simulación de Colas")

# Sidebar - Parámetros
with st.sidebar:
    st.header("⚙️ Parámetros del Sistema")
    lam_in = st.slider("Tasa de llegada (λ) [llamadas/hora]", 1.0, 50.0, 18.0)
    mu_in = st.slider("Tasa de servicio (μ) [llamadas/hora]", 1.0, 60.0, 24.0)
    t_umbral = st.number_input("Umbral de espera (minutos)", value=8.0)
    n_sim = st.number_input("Número de llamadas a simular", value=500)

# Cálculos
res = calcular_metricas_teoricas(lam_in, mu_in, t_umbral, 4)

if res is None:
    st.error("⚠️ El sistema es inestable (λ >= μ). La cola crecerá infinitamente.")
else:
    # Métricas Principales
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Utilización (ρ)", f"{res['Utilización (ρ)']*100:.1f}%")
    col2.metric("Lq (En Cola)", f"{res['Lq (Cola)社会']:.2f} ll")
    col3.metric("Wq (Espera)", f"{res['Wq (Espera cola - min)']:.2f} min")
    col4.metric("P(Wq > t)", f"{res[f'P(Wq > {t_umbral} min)']*100:.1f}%")

    # Visualizaciones
    tab1, tab2, tab3 = st.tabs(["📊 Análisis Teórico", "🎲 Simulación Monte Carlo", "📉 Sensibilidad"])

    with tab1:
        st.subheader("Distribución de Probabilidad de Estados (P_n)")
        n_vals = np.arange(0, 15)
        p_n = [(1 - (lam_in/mu_in)) * (lam_in/mu_in)**n for n in n_vals]
        
        fig, ax = plt.subplots()
        ax.bar(n_vals, p_n, color='skyblue', edgecolor='navy')
        ax.set_xlabel("Número de llamadas en el sistema (n)")
        ax.set_ylabel("Probabilidad P(n)")
        ax.set_title("Probabilidad de tener 'n' llamadas simultáneas")
        st.pyplot(fig)

    with tab2:
        st.subheader("Comparativa: Teoría vs Simulación")
        df_sim = simular_cae(lam_in, mu_in, n_sim)
        
        w_q_sim = df_sim["Espera_Cola_Min"].mean()
        
        c1, c2 = st.columns(2)
        c1.write(f"**Wq Teórico:** {res['Wq (Espera cola - min)']:.3f} min")
        c2.write(f"**Wq Simulado:** {w_q_sim:.3f} min")
        
        fig2, ax2 = plt.subplots()
        ax2.hist(df_sim["Espera_Cola_Min"], bins=20, alpha=0.7, color='green', label='Simulación')
        ax2.axvline(res['Wq (Espera cola - min)'], color='red', linestyle='--', label='Media Teórica')
        ax2.legend()
        ax2.set_title("Distribución de Tiempos de Espera en Cola")
        st.pyplot(fig2)

    with tab3:
        st.subheader("Análisis de Escenarios")
        # Escenario Base, Optimista (+20% mu), Pesimista (+20% lam)
        escenarios = {
            "Base": (lam_in, mu_in),
            "Optimista (Mejor servicio)": (lam_in, mu_in * 1.2),
            "Pesimista (Más llamadas)": (lam_in * 1.2, mu_in)
        }
        
        data_esc = []
        for nombre, (l, m) in escenarios.items():
            m_teorica = calcular_metricas_teoricas(l, m, t_umbral, 4)
            if m_teorica:
                data_esc.append({
                    "Escenario": nombre,
                    "ρ": f"{m_teorica['Utilización (ρ)']:.2f}",
                    "Wq (min)": round(m_teorica['Wq (Espera cola - min)'], 2),
                    "Prob Critica": f"{m_teorica[f'P(Wq > {t_umbral} min)']*100:.1f}%"
                })
        st.table(pd.DataFrame(data_esc))

    # Interpretación Profesional
    st.divider()
    st.subheader("📝 Conclusión Técnica")
    if res['Utilización (ρ)'] > 0.85:
        st.warning("⚠️ **Riesgo Alto:** El sistema opera cerca de su capacidad máxima. Cualquier fluctuación en la llegada provocará esperas críticas.")
    else:
        st.success("✅ **Sistema Estable:** La capacidad actual permite absorber la demanda con tiempos de espera razonables.")
    
    st.info(f"Recomendación: Para este entorno de emergencias, se sugiere mantener la probabilidad de espera prolongada (> {t_umbral} min) por debajo del 5%. Actualmente es del {res[f'P(Wq > {t_umbral} min)']*100:.1f}%.")