"""
=============================================
SISTEMA DE APUESTAS DEPORTIVAS - WEB APP
Modelo Poisson + Kelly + EV + Tracking
=============================================
"""

import streamlit as st
import numpy as np
from scipy.stats import poisson
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import os

# ============================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================
st.set_page_config(
    page_title="Sistema de Apuestas",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# ESTILOS CSS
# ============================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #1a1a2e, #16213e);
        color: #00ff88;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #1a1a2e;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #00ff88;
        margin: 0.5rem 0;
    }
    .valor-positivo {
        color: #00ff88;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .valor-negativo {
        color: #ff4444;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1a2e;
        border-radius: 5px;
        padding: 10px 20px;
    }
    .info-box {
        background: #0e1117;
        border: 1px solid #00ff88;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# FUNCIONES DE CÁLCULO
# ============================================

def calcular_poisson(ge_local, ge_visit, max_goles=8):
    """Genera matriz de probabilidades con Poisson."""
    matriz = np.zeros((max_goles, max_goles))
    for i in range(max_goles):
        for j in range(max_goles):
            matriz[i][j] = poisson.pmf(i, ge_local) * poisson.pmf(j, ge_visit)
    return matriz


def obtener_probabilidades(matriz, max_goles=8):
    """Calcula todas las probabilidades de mercados."""
    resultados = {}

    # 1X2
    prob_local = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i > j)
    prob_empate = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i == j)
    prob_visit = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i < j)

    resultados['local'] = prob_local
    resultados['empate'] = prob_empate
    resultados['visitante'] = prob_visit

    # Over/Under
    for linea in [0.5, 1.5, 2.5, 3.5, 4.5]:
        prob_under = sum(
            matriz[i][j] for i in range(max_goles)
            for j in range(max_goles) if i + j <= linea
        )
        resultados[f'over_{linea}'] = 1 - prob_under
        resultados[f'under_{linea}'] = prob_under

    # BTTS
    prob_btts = sum(
        matriz[i][j] for i in range(1, max_goles)
        for j in range(1, max_goles)
    )
    resultados['btts_si'] = prob_btts
    resultados['btts_no'] = 1 - prob_btts

    # Marcadores exactos
    marcadores = {}
    for i in range(max_goles):
        for j in range(max_goles):
            marcadores[f"{i}-{j}"] = matriz[i][j]
    resultados['marcadores'] = dict(sorted(marcadores.items(), key=lambda x: x[1], reverse=True)[:10])

    # Handicap
    for h in [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]:
        prob_h = sum(
            matriz[i][j] for i in range(max_goles)
            for j in range(max_goles) if (i - j) > h
        )
        resultados[f'handicap_{h}'] = prob_h

    return resultados


def calcular_ev(prob_real, cuota):
    """Calcula valor esperado."""
    return (prob_real * (cuota - 1)) - ((1 - prob_real) * 1)


def calcular_kelly(prob_real, cuota, fraccion=0.25):
    """Calcula Kelly fraccional."""
    b = cuota - 1
    q = 1 - prob_real
    kelly = (prob_real * b - q) / b
    return max(kelly * fraccion, 0)


def cargar_historial():
    """Carga historial de apuestas."""
    if 'historial' not in st.session_state:
        st.session_state.historial = []
    return st.session_state.historial


def guardar_apuesta(apuesta):
    """Guarda una apuesta en el historial."""
    if 'historial' not in st.session_state:
        st.session_state.historial = []
    st.session_state.historial.append(apuesta)


# ============================================
# SIDEBAR - NAVEGACIÓN
# ============================================
st.sidebar.markdown("## ⚽ Navegación")

pagina = st.sidebar.radio(
    "Selecciona herramienta:",
    [
        "🏠 Inicio",
        "📊 Analizar Partido",
        "⚡ Análisis Rápido",
        "💰 Calculadora EV",
        "📐 Calculadora Kelly",
        "🏦 Overround",
        "📝 Registrar Apuesta",
        "📈 Estadísticas"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Recuerda")
st.sidebar.markdown("""
- Solo apuesta con **EV positivo**
- Máximo **5% del bankroll** por apuesta
- Necesitas **+300 apuestas** para validar tu modelo
- **No persigas pérdidas**
""")


# ============================================
# PÁGINA: INICIO
# ============================================
if pagina == "🏠 Inicio":

    st.markdown('<div class="main-header">⚽ Sistema de Apuestas Deportivas</div>', unsafe_allow_html=True)

    st.markdown("""
    ### Bienvenido al sistema de análisis matemático de apuestas

    Este sistema usa el **Modelo de Poisson** para calcular probabilidades reales
    y compararlas con las cuotas de las casas de apuestas para encontrar **valor**.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📊 Analizar Partido")
        st.markdown("""
        Ingresa datos estadísticos de los equipos y obtén:
        - Probabilidades 1X2
        - Over/Under
        - BTTS
        - Marcadores exactos
        - Hándicap asiático
        """)

    with col2:
        st.markdown("### ⚡ Análisis Rápido")
        st.markdown("""
        Todo en uno:
        - Modelo Poisson
        - Comparación con cuotas
        - Valor Esperado
        - Tamaño de apuesta
        - Recomendación final
        """)

    with col3:
        st.markdown("### 📈 Tracking")
        st.markdown("""
        Registra tus apuestas y mide:
        - Win rate
        - Yield
        - ROI
        - Rachas
        - Rendimiento por mercado
        """)

    st.markdown("---")

    st.markdown("### 🔄 Flujo de trabajo recomendado")
    st.markdown("""
    ```
    1. Busca datos en FootyStats.org / FBref.com
    2. Usa "Análisis Rápido" para analizar el partido
    3. Ingresa las cuotas de tu casa de apuestas
    4. Solo apuesta donde haya ✅ VALOR
    5. Registra cada apuesta en "Registrar Apuesta"
    6. Revisa tus "Estadísticas" cada semana
    ```
    """)


# ============================================
# PÁGINA: ANALIZAR PARTIDO
# ============================================
elif pagina == "📊 Analizar Partido":

    st.markdown('<div class="main-header">📊 Análisis de Partido - Modelo Poisson</div>', unsafe_allow_html=True)

    # Datos de entrada
    col_liga, col_info = st.columns([2, 1])

    with col_info:
        st.info("""
        **¿De dónde saco los datos?**

        📌 **FootyStats.org** → Liga → Stats
        📌 **FBref.com** → Liga → Estadísticas
        📌 **Understat.com** → xG por equipo

        Busca el promedio de goles de la liga
        y los promedios de cada equipo como
        local y como visitante.
        """)

    with col_liga:
        st.subheader("📋 Datos de la Liga")
        col1, col2 = st.columns(2)
        with col1:
            prom_local_liga = st.number_input("Promedio goles LOCAL en la liga",
                                               min_value=0.1, max_value=5.0, value=1.35, step=0.05)
        with col2:
            prom_visit_liga = st.number_input("Promedio goles VISITANTE en la liga",
                                               min_value=0.1, max_value=5.0, value=1.05, step=0.05)

    st.markdown("---")

    col_local, col_visit = st.columns(2)

    with col_local:
        st.subheader("🏠 Equipo Local")
        equipo_local = st.text_input("Nombre", value="Equipo Local", key="local_name")
        gol_anot_local = st.number_input("Goles promedio ANOTADOS como local",
                                          min_value=0.0, max_value=5.0, value=1.50, step=0.05, key="ga_local")
        gol_rec_local = st.number_input("Goles promedio RECIBIDOS como local",
                                         min_value=0.0, max_value=5.0, value=0.80, step=0.05, key="gr_local")

    with col_visit:
        st.subheader("✈️ Equipo Visitante")
        equipo_visit = st.text_input("Nombre", value="Equipo Visitante", key="visit_name")
        gol_anot_visit = st.number_input("Goles promedio ANOTADOS como visitante",
                                          min_value=0.0, max_value=5.0, value=1.00, step=0.05, key="ga_visit")
        gol_rec_visit = st.number_input("Goles promedio RECIBIDOS como visitante",
                                         min_value=0.0, max_value=5.0, value=1.30, step=0.05, key="gr_visit")

    if st.button("🔍 ANALIZAR PARTIDO", use_container_width=True, type="primary"):

        # Cálculos
        fa_local = gol_anot_local / prom_local_liga
        fd_local = gol_rec_local / prom_visit_liga
        fa_visit = gol_anot_visit / prom_visit_liga
        fd_visit = gol_rec_visit / prom_local_liga

        ge_local = fa_local * fd_visit * prom_local_liga
        ge_visit = fa_visit * fd_local * prom_visit_liga

        matriz = calcular_poisson(ge_local, ge_visit)
        probs = obtener_probabilidades(matriz)

        # Mostrar goles esperados
        st.markdown("---")
        st.subheader(f"⚽ {equipo_local} vs {equipo_visit}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(f"Goles esperados {equipo_local}", f"{ge_local:.2f}")
        col2.metric(f"Goles esperados {equipo_visit}", f"{ge_visit:.2f}")
        col3.metric("Fuerza ataque local", f"{fa_local:.3f}")
        col4.metric("Fuerza ataque visitante", f"{fa_visit:.3f}")

        # Tabs de resultados
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["1X2", "Over/Under", "BTTS", "Marcadores", "Hándicap"])

        with tab1:
            st.subheader("Resultado 1X2")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(f"🏠 {equipo_local}", f"{probs['local']*100:.1f}%")
                st.caption(f"Cuota justa: {1/probs['local']:.2f}")

            with col2:
                st.metric("🤝 Empate", f"{probs['empate']*100:.1f}%")
                st.caption(f"Cuota justa: {1/probs['empate']:.2f}")

            with col3:
                st.metric(f"✈️ {equipo_visit}", f"{probs['visitante']*100:.1f}%")
                st.caption(f"Cuota justa: {1/probs['visitante']:.2f}")

            # Gráfico 1X2
            fig = go.Figure(data=[go.Bar(
                x=[equipo_local, 'Empate', equipo_visit],
                y=[probs['local']*100, probs['empate']*100, probs['visitante']*100],
                marker_color=['#00ff88', '#ffaa00', '#ff4444'],
                text=[f"{probs['local']*100:.1f}%", f"{probs['empate']*100:.1f}%", f"{probs['visitante']*100:.1f}%"],
                textposition='auto'
            )])
            fig.update_layout(
                title="Probabilidades 1X2",
                yaxis_title="Probabilidad (%)",
                template="plotly_dark",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("Over/Under")

            data_ou = []
            for linea in [0.5, 1.5, 2.5, 3.5, 4.5]:
                over = probs[f'over_{linea}']
                under = probs[f'under_{linea}']
                data_ou.append({
                    'Línea': linea,
                    'Over %': f"{over*100:.1f}%",
                    'Over Cuota Justa': f"{1/over:.2f}",
                    'Under %': f"{under*100:.1f}%",
                    'Under Cuota Justa': f"{1/under:.2f}"
                })

            st.dataframe(pd.DataFrame(data_ou), use_container_width=True, hide_index=True)

            # Gráfico Over/Under
            lineas = [0.5, 1.5, 2.5, 3.5, 4.5]
            overs = [probs[f'over_{l}']*100 for l in lineas]
            unders = [probs[f'under_{l}']*100 for l in lineas]

            fig = go.Figure()
            fig.add_trace(go.Bar(name='Over', x=[str(l) for l in lineas], y=overs, marker_color='#00ff88'))
            fig.add_trace(go.Bar(name='Under', x=[str(l) for l in lineas], y=unders, marker_color='#ff4444'))
            fig.update_layout(barmode='group', template="plotly_dark", title="Over vs Under", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.subheader("Ambos Equipos Anotan (BTTS)")
            col1, col2 = st.columns(2)

            with col1:
                st.metric("✅ BTTS Sí", f"{probs['btts_si']*100:.1f}%")
                st.caption(f"Cuota justa: {1/probs['btts_si']:.2f}")

            with col2:
                st.metric("❌ BTTS No", f"{probs['btts_no']*100:.1f}%")
                st.caption(f"Cuota justa: {1/probs['btts_no']:.2f}")

            fig = go.Figure(data=[go.Pie(
                labels=['BTTS Sí', 'BTTS No'],
                values=[probs['btts_si'], probs['btts_no']],
                marker_colors=['#00ff88', '#ff4444'],
                hole=0.4
            )])
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.subheader("Top 10 Marcadores Exactos")

            data_marc = []
            for marcador, prob in probs['marcadores'].items():
                data_marc.append({
                    'Marcador': marcador,
                    'Probabilidad': f"{prob*100:.1f}%",
                    'Cuota Justa': f"{1/prob:.2f}"
                })

            st.dataframe(pd.DataFrame(data_marc), use_container_width=True, hide_index=True)

            # Gráfico marcadores
            marcs = list(probs['marcadores'].keys())
            probs_marc = [probs['marcadores'][m]*100 for m in marcs]

            fig = go.Figure(data=[go.Bar(
                x=marcs, y=probs_marc,
                marker_color='#00ff88',
                text=[f"{p:.1f}%" for p in probs_marc],
                textposition='auto'
            )])
            fig.update_layout(template="plotly_dark", title="Marcadores más probables", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with tab5:
            st.subheader("Hándicap Asiático - Local")

            data_h = []
            for h in [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]:
                prob_h = probs[f'handicap_{h}']
                if prob_h > 0:
                    data_h.append({
                        'Hándicap': f"{h:+.1f}",
                        'Probabilidad': f"{prob_h*100:.1f}%",
                        'Cuota Justa': f"{1/prob_h:.2f}"
                    })

            st.dataframe(pd.DataFrame(data_h), use_container_width=True, hide_index=True)

        # Guardar en session state para uso en otras páginas
        st.session_state.ultimo_analisis = probs
        st.session_state.ultimo_partido = f"{equipo_local} vs {equipo_visit}"


# ============================================
# PÁGINA: ANÁLISIS RÁPIDO
# ============================================
elif pagina == "⚡ Análisis Rápido":

    st.markdown('<div class="main-header">⚡ Análisis Rápido - Todo en Uno</div>', unsafe_allow_html=True)

    st.markdown("Ingresa los datos del partido Y las cuotas de la casa para ver dónde hay valor.")

    col_datos, col_cuotas = st.columns(2)

    with col_datos:
        st.subheader("📋 Datos Estadísticos")

        st.markdown("**Liga:**")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            r_prom_local = st.number_input("Prom. goles LOCAL liga", 0.1, 5.0, 1.35, 0.05, key="r_pl")
        with r_col2:
            r_prom_visit = st.number_input("Prom. goles VISIT liga", 0.1, 5.0, 1.05, 0.05, key="r_pv")

        st.markdown("**Equipo Local:**")
        r_eq_local = st.text_input("Nombre local", "Local", key="r_local")
        r_col3, r_col4 = st.columns(2)
        with r_col3:
            r_ga_local = st.number_input("Goles anotados (local)", 0.0, 5.0, 1.50, 0.05, key="r_gal")
        with r_col4:
            r_gr_local = st.number_input("Goles recibidos (local)", 0.0, 5.0, 0.80, 0.05, key="r_grl")

        st.markdown("**Equipo Visitante:**")
        r_eq_visit = st.text_input("Nombre visitante", "Visitante", key="r_visit")
        r_col5, r_col6 = st.columns(2)
        with r_col5:
            r_ga_visit = st.number_input("Goles anotados (visit)", 0.0, 5.0, 1.00, 0.05, key="r_gav")
        with r_col6:
            r_gr_visit = st.number_input("Goles recibidos (visit)", 0.0, 5.0, 1.30, 0.05, key="r_grv")

        r_bankroll = st.number_input("💰 Tu bankroll ($)", min_value=1000, value=500000, step=50000, key="r_bank")

    with col_cuotas:
        st.subheader("🏪 Cuotas de la Casa")
        st.caption("Deja en 0 los mercados que no quieras analizar")

        st.markdown("**1X2:**")
        c_local = st.number_input(f"Cuota victoria {r_eq_local}", 0.0, 50.0, 0.0, 0.05, key="c_local")
        c_empate = st.number_input("Cuota empate", 0.0, 50.0, 0.0, 0.05, key="c_empate")
        c_visit = st.number_input(f"Cuota victoria {r_eq_visit}", 0.0, 50.0, 0.0, 0.05, key="c_visit")

        st.markdown("**Over/Under 2.5:**")
        c_over = st.number_input("Cuota Over 2.5", 0.0, 50.0, 0.0, 0.05, key="c_over")
        c_under = st.number_input("Cuota Under 2.5", 0.0, 50.0, 0.0, 0.05, key="c_under")

        st.markdown("**BTTS:**")
        c_btts_si = st.number_input("Cuota BTTS Sí", 0.0, 50.0, 0.0, 0.05, key="c_btts_si")
        c_btts_no = st.number_input("Cuota BTTS No", 0.0, 50.0, 0.0, 0.05, key="c_btts_no")

    if st.button("🚀 ANALIZAR TODO", use_container_width=True, type="primary"):

        # Calcular modelo
        fa_l = r_ga_local / r_prom_local
        fd_l = r_gr_local / r_prom_visit
        fa_v = r_ga_visit / r_prom_visit
        fd_v = r_gr_visit / r_prom_local

        ge_l = fa_l * fd_v * r_prom_local
        ge_v = fa_v * fd_l * r_prom_visit

        matriz = calcular_poisson(ge_l, ge_v)
        probs = obtener_probabilidades(matriz)

        st.markdown("---")
        st.subheader(f"⚽ {r_eq_local} {ge_l:.2f} - {ge_v:.2f} {r_eq_visit}")

        # Armar mercados para analizar
        mercados = []
        if c_local > 0:
            mercados.append((f"Victoria {r_eq_local}", probs['local'], c_local))
        if c_empate > 0:
            mercados.append(("Empate", probs['empate'], c_empate))
        if c_visit > 0:
            mercados.append((f"Victoria {r_eq_visit}", probs['visitante'], c_visit))
        if c_over > 0:
            mercados.append(("Over 2.5", probs['over_2.5'], c_over))
        if c_under > 0:
            mercados.append(("Under 2.5", probs['under_2.5'], c_under))
        if c_btts_si > 0:
            mercados.append(("BTTS Sí", probs['btts_si'], c_btts_si))
        if c_btts_no > 0:
            mercados.append(("BTTS No", probs['btts_no'], c_btts_no))

        if not mercados:
            st.warning("Ingresa al menos una cuota para analizar")
        else:
            # Tabla de resultados
            resultados = []
            for nombre, prob, cuota in mercados:
                ev = calcular_ev(prob, cuota)
                kelly = calcular_kelly(prob, cuota)
                monto = min(r_bankroll * kelly, r_bankroll * 0.05) if ev > 0 else 0
                cuota_justa = 1/prob if prob > 0 else 0

                resultados.append({
                    'Mercado': nombre,
                    'Prob. Modelo': f"{prob*100:.1f}%",
                    'Prob. Casa': f"{(1/cuota)*100:.1f}%",
                    'Cuota': cuota,
                    'Cuota Justa': round(cuota_justa, 2),
                    'EV': round(ev, 4),
                    'Kelly %': f"{kelly*100:.2f}%",
                    'Apostar': f"${monto:,.0f}",
                    'Veredicto': '✅ VALOR' if ev > 0 else '❌ NO'
                })

            df = pd.DataFrame(resultados)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Resumen visual
            st.markdown("---")
            st.subheader("📋 Resumen de Recomendaciones")

            for r in resultados:
                if '✅' in r['Veredicto']:
                    st.success(f"**{r['Mercado']}** → Apostar **{r['Apostar']}** | EV: {r['EV']} | {r['Veredicto']}")
                else:
                    st.error(f"**{r['Mercado']}** → No apostar | EV: {r['EV']} | {r['Veredicto']}")

            # Gráfico de EV
            fig = go.Figure(data=[go.Bar(
                x=[r['Mercado'] for r in resultados],
                y=[r['EV'] for r in resultados],
                marker_color=['#00ff88' if r['EV'] > 0 else '#ff4444' for r in resultados],
                text=[f"{r['EV']:+.4f}" for r in resultados],
                textposition='auto'
            )])
            fig.update_layout(
                title="Valor Esperado por Mercado",
                yaxis_title="EV",
                template="plotly_dark",
                height=400
            )
            fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
            st.plotly_chart(fig, use_container_width=True)


# ============================================
# PÁGINA: CALCULADORA EV
# ============================================
elif pagina == "💰 Calculadora EV":

    st.markdown('<div class="main-header">💰 Calculadora de Valor Esperado</div>', unsafe_allow_html=True)

    st.markdown("""
    > **¿De dónde saco la probabilidad?** Del análisis Poisson (📊 Analizar Partido).
    > Ese porcentaje es tu probabilidad. Aquí lo comparas con la cuota de la casa.
    """)

    col1, col2 = st.columns(2)

    with col1:
        ev_prob = st.slider("Probabilidad de tu modelo (%)", 1, 99, 55)
        ev_prob_decimal = ev_prob / 100

    with col2:
        ev_cuota = st.number_input("Cuota decimal de la casa", 1.01, 50.0, 2.10, 0.05)

    if st.button("📊 CALCULAR VALOR", use_container_width=True, type="primary"):

        prob_implicita = 1 / ev_cuota
        ev = calcular_ev(ev_prob_decimal, ev_cuota)
        cuota_justa = 1 / ev_prob_decimal
        edge = ev_prob_decimal - prob_implicita

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tu probabilidad", f"{ev_prob}%")
        col2.metric("Prob. de la casa", f"{prob_implicita*100:.1f}%")
        col3.metric("Cuota justa", f"{cuota_justa:.2f}")
        col4.metric("Edge", f"{edge*100:.1f}%")

        st.markdown("---")

        if ev > 0:
            st.success(f"""
            ### ✅ HAY VALOR
            **EV = {ev:+.4f}**

            Por cada **$1.000** apostados, ganas **~${ev*1000:.0f}** en promedio a largo plazo.

            La casa te paga como si la probabilidad fuera {prob_implicita*100:.1f}%,
            pero realmente es {ev_prob}%. Esa diferencia es tu ventaja.
            """)
        else:
            st.error(f"""
            ### ❌ NO HAY VALOR
            **EV = {ev:+.4f}**

            Por cada **$1.000** apostados, pierdes **~${abs(ev)*1000:.0f}** en promedio.

            La cuota tendría que ser mínimo **{cuota_justa:.2f}** para que valga la pena.
            """)

        # Gráfico comparativo
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Tu Modelo', 'La Casa'],
            y=[ev_prob, prob_implicita*100],
            marker_color=['#00ff88', '#ff4444'],
            text=[f"{ev_prob}%", f"{prob_implicita*100:.1f}%"],
            textposition='auto'
        ))
        fig.update_layout(title="Tu probabilidad vs La casa", template="plotly_dark", height=400,
                         yaxis_title="Probabilidad (%)")
        st.plotly_chart(fig, use_container_width=True)


# ============================================
# PÁGINA: CALCULADORA KELLY
# ============================================
elif pagina == "📐 Calculadora Kelly":

    st.markdown('<div class="main-header">📐 Criterio de Kelly - Tamaño de Apuesta</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        k_bankroll = st.number_input("💰 Tu bankroll ($)", min_value=1000, value=500000, step=50000, key="k_bank")
        k_prob = st.slider("Probabilidad real (%)", 1, 99, 55, key="k_prob")
        k_prob_decimal = k_prob / 100

    with col2:
        k_cuota = st.number_input("Cuota decimal", 1.01, 50.0, 2.10, 0.05, key="k_cuota")
        k_fraccion = st.select_slider(
            "Fracción de Kelly",
            options=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0],
            value=0.25,
            format_func=lambda x: f"{x*100:.0f}% ({'Conservador' if x <= 0.2 else 'Recomendado' if x <= 0.3 else 'Agresivo' if x <= 0.5 else 'Muy agresivo'})"
        )

    if st.button("📐 CALCULAR KELLY", use_container_width=True, type="primary"):

        ev = calcular_ev(k_prob_decimal, k_cuota)
        b = k_cuota - 1
        q = 1 - k_prob_decimal
        kelly_full = max((k_prob_decimal * b - q) / b, 0)
        kelly_frac = kelly_full * k_fraccion
        monto = min(k_bankroll * kelly_frac, k_bankroll * 0.05)

        col1, col2, col3 = st.columns(3)
        col1.metric("Kelly Completo", f"{kelly_full*100:.2f}%")
        col2.metric(f"Kelly ×{k_fraccion}", f"{kelly_frac*100:.2f}%")
        col3.metric("EV", f"{ev:+.4f}")

        st.markdown("---")

        if kelly_frac > 0:
            limitado = k_bankroll * kelly_frac > k_bankroll * 0.05

            st.success(f"""
            ### 💰 Apostar: ${monto:,.0f}

            - Ganancia potencial: **${monto * b:,.0f}**
            - Pérdida si falla: **${monto:,.0f}**
            {"- ⚠️ Se limitó al 5% del bankroll por seguridad" if limitado else ""}
            """)

            # Simulación de crecimiento
            st.subheader("📈 Simulación de crecimiento (100 apuestas)")

            np.random.seed(42)
            bankroll_sim = k_bankroll
            historico = [bankroll_sim]

            for _ in range(100):
                apuesta = min(bankroll_sim * kelly_frac, bankroll_sim * 0.05)
                if np.random.random() < k_prob_decimal:
                    bankroll_sim += apuesta * b
                else:
                    bankroll_sim -= apuesta
                historico.append(bankroll_sim)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=historico, mode='lines',
                line=dict(color='#00ff88', width=2),
                name='Bankroll'
            ))
            fig.add_hline(y=k_bankroll, line_dash="dash", line_color="white", opacity=0.3)
            fig.update_layout(
                title="Simulación de bankroll (100 apuestas)",
                xaxis_title="Número de apuesta",
                yaxis_title="Bankroll ($)",
                template="plotly_dark",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

            st.caption("⚠️ Esta es UNA simulación. Los resultados reales varían. El EV positivo solo se materializa a largo plazo (+300 apuestas).")

        else:
            st.error("### ❌ Kelly = 0. No hay valor. NO APOSTAR.")


# ============================================
# PÁGINA: OVERROUND
# ============================================
elif pagina == "🏦 Overround":

    st.markdown('<div class="main-header">🏦 Calculadora de Overround</div>', unsafe_allow_html=True)

    st.markdown("Calcula cuánto margen se queda la casa de apuestas.")

    n_cuotas = st.radio("Tipo de mercado:", [2, 3], format_func=lambda x: f"{x} opciones ({'Over/Under, BTTS' if x==2 else '1X2'})")

    cuotas = []
    cols = st.columns(n_cuotas)
    for i in range(n_cuotas):
        with cols[i]:
            c = st.number_input(f"Cuota {i+1}", 1.01, 100.0, 2.0 + i*0.5, 0.05, key=f"ov_{i}")
            cuotas.append(c)

    if st.button("🔍 CALCULAR OVERROUND", use_container_width=True, type="primary"):

        suma = sum(1/c for c in cuotas)
        overround = (suma - 1) * 100

        col1, col2 = st.columns(2)
        col1.metric("Suma de probabilidades", f"{suma*100:.2f}%")

        if overround < 5:
            col2.metric("Margen de la casa", f"{overround:.2f}%", "Bajo ✅")
        elif overround < 10:
            col2.metric("Margen de la casa", f"{overround:.2f}%", "Normal ⚠️")
        else:
            col2.metric("Margen de la casa", f"{overround:.2f}%", "Alto ❌")

        st.markdown("---")
        st.subheader("Cuotas justas (sin margen)")

        data_ov = []
        for i, c in enumerate(cuotas):
            prob_real = (1/c) / suma
            cuota_justa = 1/prob_real
            data_ov.append({
                'Cuota Original': c,
                'Prob. Implícita': f"{(1/c)*100:.1f}%",
                'Prob. Real (sin margen)': f"{prob_real*100:.1f}%",
                'Cuota Justa': round(cuota_justa, 2)
            })

        st.dataframe(pd.DataFrame(data_ov), use_container_width=True, hide_index=True)


# ============================================
# PÁGINA: REGISTRAR APUESTA
# ============================================
elif pagina == "📝 Registrar Apuesta":

    st.markdown('<div class="main-header">📝 Registrar Apuesta</div>', unsafe_allow_html=True)

    historial = cargar_historial()

    tab_nueva, tab_resultado, tab_historial = st.tabs(["Nueva Apuesta", "Actualizar Resultado", "Ver Historial"])

    with tab_nueva:
        col1, col2 = st.columns(2)

        with col1:
            reg_partido = st.text_input("Partido", placeholder="Nacional vs Junior")
            reg_mercado = st.selectbox("Mercado", [
                "Victoria Local", "Empate", "Victoria Visitante",
                "Over 0.5", "Over 1.5", "Over 2.5", "Over 3.5", "Over 4.5",
                "Under 0.5", "Under 1.5", "Under 2.5", "Under 3.5", "Under 4.5",
                "BTTS Sí", "BTTS No",
                "Hándicap", "Marcador Exacto", "Otro"
            ])
            reg_otro = ""
            if reg_mercado == "Otro":
                reg_otro = st.text_input("Especifica el mercado")

        with col2:
            reg_cuota = st.number_input("Cuota", 1.01, 50.0, 2.00, 0.05, key="reg_cuota")
            reg_prob = st.number_input("Probabilidad modelo (0-1)", 0.01, 0.99, 0.55, 0.01, key="reg_prob")
            reg_monto = st.number_input("Monto apostado ($)", 1000, 99999999, 10000, 1000, key="reg_monto")

        if st.button("💾 REGISTRAR APUESTA", use_container_width=True, type="primary"):
            ev = calcular_ev(reg_prob, reg_cuota)
            mercado_final = reg_otro if reg_mercado == "Otro" else reg_mercado

            apuesta = {
                'id': len(historial) + 1,
                'fecha': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'partido': reg_partido,
                'mercado': mercado_final,
                'cuota': reg_cuota,
                'prob_modelo': reg_prob,
                'ev': round(ev, 4),
                'monto': reg_monto,
                'resultado': 'Pendiente',
                'ganancia': 0
            }
            guardar_apuesta(apuesta)

            if ev > 0:
                st.success(f"✅ Apuesta #{apuesta['id']} registrada | EV: {ev:+.4f}")
            else:
                st.warning(f"⚠️ Apuesta #{apuesta['id']} registrada | EV: {ev:+.4f} (sin valor)")

    with tab_resultado:
        pendientes = [a for a in historial if a['resultado'] == 'Pendiente']

        if not pendientes:
            st.info("No hay apuestas pendientes")
        else:
            for a in pendientes:
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**#{a['id']}** | {a['partido']} | {a['mercado']} | Cuota: {a['cuota']} | ${a['monto']:,}")
                with col2:
                    if st.button(f"✅ Ganó", key=f"gan_{a['id']}"):
                        a['resultado'] = 'Ganada'
                        a['ganancia'] = a['monto'] * (a['cuota'] - 1)
                        st.success(f"Ganancia: +${a['ganancia']:,.0f}")
                        st.rerun()
                with col3:
                    if st.button(f"❌ Perdió", key=f"per_{a['id']}"):
                        a['resultado'] = 'Perdida'
                        a['ganancia'] = -a['monto']
                        st.error(f"Pérdida: -${a['monto']:,.0f}")
                        st.rerun()

    with tab_historial:
        if not historial:
            st.info("No hay apuestas registradas")
        else:
            df_hist = pd.DataFrame(historial)
            df_hist_display = df_hist.copy()
            df_hist_display['monto'] = df_hist_display['monto'].apply(lambda x: f"${x:,.0f}")
            df_hist_display['ganancia'] = df_hist_display['ganancia'].apply(lambda x: f"${x:+,.0f}")
            st.dataframe(df_hist_display, use_container_width=True, hide_index=True)


# ============================================
# PÁGINA: ESTADÍSTICAS
# ============================================
elif pagina == "📈 Estadísticas":

    st.markdown('<div class="main-header">📈 Estadísticas de Rendimiento</div>', unsafe_allow_html=True)

    historial = cargar_historial()
    resueltas = [a for a in historial if a['resultado'] in ['Ganada', 'Perdida']]

    if not resueltas:
        st.warning("No hay apuestas resueltas. Registra apuestas y actualiza sus resultados para ver estadísticas.")
    else:
        total = len(resueltas)
        ganadas = len([a for a in resueltas if a['resultado'] == 'Ganada'])
        perdidas = total - ganadas
        total_apostado = sum(a['monto'] for a in resueltas)
        ganancia_total = sum(a['ganancia'] for a in resueltas)
        win_rate = ganadas / total
        yield_pct = (ganancia_total / total_apostado * 100) if total_apostado > 0 else 0

        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Apuestas", total)
        col2.metric("Win Rate", f"{win_rate*100:.1f}%")
        col3.metric("Ganancia/Pérdida", f"${ganancia_total:+,.0f}")
        col4.metric("Yield", f"{yield_pct:+.2f}%")

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Ganadas", ganadas)
        col6.metric("Perdidas", perdidas)
        col7.metric("Total Apostado", f"${total_apostado:,.0f}")
        col8.metric("Cuota Promedio", f"{np.mean([a['cuota'] for a in resueltas]):.2f}")

        st.markdown("---")

        # Gráfico de evolución de bankroll
        st.subheader("📈 Evolución de Ganancias")
        ganancias_acum = np.cumsum([a['ganancia'] for a in resueltas])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=ganancias_acum, mode='lines+markers',
            line=dict(color='#00ff88' if ganancias_acum[-1] >= 0 else '#ff4444', width=2),
            name='Ganancia acumulada'
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.3)
        fig.update_layout(
            xaxis_title="Número de apuesta",
            yaxis_title="Ganancia acumulada ($)",
            template="plotly_dark",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        # Gráfico por mercado
        st.subheader("📊 Rendimiento por Mercado")
        por_mercado = {}
        for a in resueltas:
            m = a['mercado']
            if m not in por_mercado:
                por_mercado[m] = {'ganancia': 0, 'total': 0, 'ganadas': 0}
            por_mercado[m]['ganancia'] += a['ganancia']
            por_mercado[m]['total'] += 1
            if a['resultado'] == 'Ganada':
                por_mercado[m]['ganadas'] += 1

        data_mercado = []
        for m, stats in por_mercado.items():
            data_mercado.append({
                'Mercado': m,
                'Apuestas': stats['total'],
                'Ganadas': stats['ganadas'],
                'Win Rate': f"{stats['ganadas']/stats['total']*100:.0f}%",
                'Ganancia': f"${stats['ganancia']:+,.0f}"
            })

        st.dataframe(pd.DataFrame(data_mercado), use_container_width=True, hide_index=True)

        if total < 300:
            st.warning(f"""
            ⚠️ Llevas **{total} apuestas**. Necesitas mínimo **300-500** para saber si tu modelo
            realmente funciona o si es suerte. Sigue registrando.
            """)
