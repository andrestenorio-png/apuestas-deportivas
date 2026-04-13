import streamlit as st
import numpy as np
from scipy.stats import poisson
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="Sistema de Apuestas",
    page_icon="⚽",
    layout="wide"
)

# ============================================
# FUNCIONES
# ============================================

def calcular_poisson(ge_local, ge_visit, max_goles=8):
    matriz = np.zeros((max_goles, max_goles))
    for i in range(max_goles):
        for j in range(max_goles):
            matriz[i][j] = poisson.pmf(i, ge_local) * poisson.pmf(j, ge_visit)
    return matriz


def obtener_probabilidades(matriz, max_goles=8):
    resultados = {}

    prob_local = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i > j)
    prob_empate = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i == j)
    prob_visit = sum(matriz[i][j] for i in range(max_goles) for j in range(max_goles) if i < j)

    resultados['local'] = prob_local
    resultados['empate'] = prob_empate
    resultados['visitante'] = prob_visit

    for linea in [0.5, 1.5, 2.5, 3.5, 4.5]:
        prob_under = sum(
            matriz[i][j] for i in range(max_goles)
            for j in range(max_goles) if i + j <= linea
        )
        resultados[f'over_{linea}'] = 1 - prob_under
        resultados[f'under_{linea}'] = prob_under

    prob_btts = sum(
        matriz[i][j] for i in range(1, max_goles)
        for j in range(1, max_goles)
    )
    resultados['btts_si'] = prob_btts
    resultados['btts_no'] = 1 - prob_btts

    marcadores = {}
    for i in range(max_goles):
        for j in range(max_goles):
            marcadores[f"{i}-{j}"] = matriz[i][j]
    resultados['marcadores'] = dict(sorted(marcadores.items(), key=lambda x: x[1], reverse=True)[:10])

    for h in [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]:
        prob_h = sum(
            matriz[i][j] for i in range(max_goles)
            for j in range(max_goles) if (i - j) > h
        )
        resultados[f'handicap_{h}'] = prob_h

    return resultados


def calcular_ev(prob_real, cuota):
    return (prob_real * (cuota - 1)) - ((1 - prob_real) * 1)


def calcular_kelly(prob_real, cuota, fraccion=0.25):
    b = cuota - 1
    q = 1 - prob_real
    kelly = (prob_real * b - q) / b
    return max(kelly * fraccion, 0)


# ============================================
# HISTORIAL EN SESSION STATE
# ============================================
if 'historial' not in st.session_state:
    st.session_state.historial = []


# ============================================
# SIDEBAR
# ============================================
st.sidebar.title("⚽ Navegación")

pagina = st.sidebar.radio(
    "Herramienta:",
    [
        "Inicio",
        "Analizar Partido",
        "Analisis Rapido",
        "Calculadora EV",
        "Calculadora Kelly",
        "Overround",
        "Registrar Apuesta",
        "Estadisticas"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Recuerda:**")
st.sidebar.markdown("- Solo apuesta con EV positivo")
st.sidebar.markdown("- Maximo 5% del bankroll")
st.sidebar.markdown("- Minimo 300 apuestas para validar")
st.sidebar.markdown("- No persigas perdidas")


# ============================================
# INICIO
# ============================================
if pagina == "Inicio":

    st.title("⚽ Sistema de Apuestas Deportivas")
    st.markdown("### Analisis matematico con Modelo de Poisson + Kelly + EV")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📊 Analizar Partido")
        st.write("Ingresa datos estadisticos y obtiene probabilidades de todos los mercados.")

    with col2:
        st.subheader("⚡ Analisis Rapido")
        st.write("Todo en uno: Poisson + cuotas de la casa + EV + Kelly + recomendacion.")

    with col3:
        st.subheader("📈 Tracking")
        st.write("Registra apuestas, actualiza resultados y mide tu rendimiento.")

    st.markdown("---")
    st.subheader("Flujo de trabajo")
    st.write("1. Busca datos en FootyStats.org o FBref.com")
    st.write("2. Usa Analisis Rapido para analizar el partido")
    st.write("3. Ingresa las cuotas de tu casa de apuestas")
    st.write("4. Solo apuesta donde haya valor positivo")
    st.write("5. Registra cada apuesta")
    st.write("6. Revisa tus estadisticas cada semana")


# ============================================
# ANALIZAR PARTIDO
# ============================================
elif pagina == "Analizar Partido":

    st.title("📊 Analisis de Partido - Modelo Poisson")

    st.info("Busca los datos en FootyStats.org o FBref.com antes de empezar.")

    st.subheader("Datos de la Liga")
    col1, col2 = st.columns(2)
    with col1:
        prom_local_liga = st.number_input("Promedio goles LOCAL en la liga", 0.1, 5.0, 1.35, 0.05)
    with col2:
        prom_visit_liga = st.number_input("Promedio goles VISITANTE en la liga", 0.1, 5.0, 1.05, 0.05)

    st.markdown("---")

    col_l, col_v = st.columns(2)

    with col_l:
        st.subheader("🏠 Equipo Local")
        equipo_local = st.text_input("Nombre", "Equipo Local", key="p_local")
        gol_anot_local = st.number_input("Goles prom. ANOTADOS como local", 0.0, 5.0, 1.50, 0.05, key="p_gal")
        gol_rec_local = st.number_input("Goles prom. RECIBIDOS como local", 0.0, 5.0, 0.80, 0.05, key="p_grl")

    with col_v:
        st.subheader("✈️ Equipo Visitante")
        equipo_visit = st.text_input("Nombre", "Equipo Visitante", key="p_visit")
        gol_anot_visit = st.number_input("Goles prom. ANOTADOS como visitante", 0.0, 5.0, 1.00, 0.05, key="p_gav")
        gol_rec_visit = st.number_input("Goles prom. RECIBIDOS como visitante", 0.0, 5.0, 1.30, 0.05, key="p_grv")

    if st.button("ANALIZAR PARTIDO", use_container_width=True, type="primary"):

        fa_local = gol_anot_local / prom_local_liga
        fd_local = gol_rec_local / prom_visit_liga
        fa_visit = gol_anot_visit / prom_visit_liga
        fd_visit = gol_rec_visit / prom_local_liga

        ge_local = fa_local * fd_visit * prom_local_liga
        ge_visit = fa_visit * fd_local * prom_visit_liga

        matriz = calcular_poisson(ge_local, ge_visit)
        probs = obtener_probabilidades(matriz)

        st.markdown("---")
        st.subheader(f"Resultados: {equipo_local} vs {equipo_visit}")

        col1, col2 = st.columns(2)
        col1.metric(f"Goles esperados {equipo_local}", f"{ge_local:.2f}")
        col2.metric(f"Goles esperados {equipo_visit}", f"{ge_visit:.2f}")

        # 1X2
        st.markdown("---")
        st.subheader("Resultado 1X2")
        col1, col2, col3 = st.columns(3)
        col1.metric(f"{equipo_local}", f"{probs['local']*100:.1f}%", f"Cuota justa: {1/probs['local']:.2f}")
        col2.metric("Empate", f"{probs['empate']*100:.1f}%", f"Cuota justa: {1/probs['empate']:.2f}")
        col3.metric(f"{equipo_visit}", f"{probs['visitante']*100:.1f}%", f"Cuota justa: {1/probs['visitante']:.2f}")

        fig = go.Figure(data=[go.Bar(
            x=[equipo_local, 'Empate', equipo_visit],
            y=[probs['local']*100, probs['empate']*100, probs['visitante']*100],
            marker_color=['#00ff88', '#ffaa00', '#ff4444'],
            text=[f"{probs['local']*100:.1f}%", f"{probs['empate']*100:.1f}%", f"{probs['visitante']*100:.1f}%"],
            textposition='auto'
        )])
        fig.update_layout(title="Probabilidades 1X2", yaxis_title="Probabilidad (%)", template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Over/Under
        st.markdown("---")
        st.subheader("Over / Under")

        data_ou = []
        for linea in [0.5, 1.5, 2.5, 3.5, 4.5]:
            over = probs[f'over_{linea}']
            under = probs[f'under_{linea}']
            data_ou.append({
                'Linea': linea,
                'Over': f"{over*100:.1f}%",
                'Cuota Justa Over': round(1/over, 2),
                'Under': f"{under*100:.1f}%",
                'Cuota Justa Under': round(1/under, 2)
            })

        st.dataframe(pd.DataFrame(data_ou), use_container_width=True, hide_index=True)

        # BTTS
        st.markdown("---")
        st.subheader("Ambos Anotan (BTTS)")
        col1, col2 = st.columns(2)
        col1.metric("BTTS Si", f"{probs['btts_si']*100:.1f}%", f"Cuota justa: {1/probs['btts_si']:.2f}")
        col2.metric("BTTS No", f"{probs['btts_no']*100:.1f}%", f"Cuota justa: {1/probs['btts_no']:.2f}")

        # Marcadores
        st.markdown("---")
        st.subheader("Top 10 Marcadores Exactos")

        data_marc = []
        for marcador, prob in probs['marcadores'].items():
            data_marc.append({
                'Marcador': marcador,
                'Probabilidad': f"{prob*100:.1f}%",
                'Cuota Justa': round(1/prob, 2)
            })
        st.dataframe(pd.DataFrame(data_marc), use_container_width=True, hide_index=True)

        # Handicap
        st.markdown("---")
        st.subheader("Handicap Asiatico - Local")

        data_h = []
        for h in [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]:
            prob_h = probs[f'handicap_{h}']
            if prob_h > 0 and prob_h < 1:
                data_h.append({
                    'Handicap': f"{h:+.1f}",
                    'Probabilidad': f"{prob_h*100:.1f}%",
                    'Cuota Justa': round(1/prob_h, 2)
                })
        st.dataframe(pd.DataFrame(data_h), use_container_width=True, hide_index=True)


# ============================================
# ANALISIS RAPIDO
# ============================================
elif pagina == "Analisis Rapido":

    st.title("⚡ Analisis Rapido - Todo en Uno")
    st.write("Ingresa datos del partido + cuotas de la casa = recomendacion completa")

    col_datos, col_cuotas = st.columns(2)

    with col_datos:
        st.subheader("Datos Estadisticos")

        st.write("**Liga:**")
        c1, c2 = st.columns(2)
        with c1:
            r_pl = st.number_input("Prom. goles LOCAL liga", 0.1, 5.0, 1.35, 0.05, key="r_pl")
        with c2:
            r_pv = st.number_input("Prom. goles VISIT liga", 0.1, 5.0, 1.05, 0.05, key="r_pv")

        st.write("**Equipo Local:**")
        r_local = st.text_input("Nombre local", "Local", key="r_local")
        c3, c4 = st.columns(2)
        with c3:
            r_gal = st.number_input("Goles anotados", 0.0, 5.0, 1.50, 0.05, key="r_gal")
        with c4:
            r_grl = st.number_input("Goles recibidos", 0.0, 5.0, 0.80, 0.05, key="r_grl")

        st.write("**Equipo Visitante:**")
        r_visit = st.text_input("Nombre visitante", "Visitante", key="r_visit")
        c5, c6 = st.columns(2)
        with c5:
            r_gav = st.number_input("Goles anotados ", 0.0, 5.0, 1.00, 0.05, key="r_gav")
        with c6:
            r_grv = st.number_input("Goles recibidos ", 0.0, 5.0, 1.30, 0.05, key="r_grv")

        r_bank = st.number_input("Tu bankroll ($)", 1000, 999999999, 500000, 50000, key="r_bank")

    with col_cuotas:
        st.subheader("Cuotas de la Casa")
        st.caption("Deja en 0 los que no quieras analizar")

        st.write("**1X2:**")
        c_local = st.number_input(f"Victoria {r_local}", 0.0, 50.0, 0.0, 0.05, key="c_local")
        c_empate = st.number_input("Empate", 0.0, 50.0, 0.0, 0.05, key="c_empate")
        c_visit = st.number_input(f"Victoria {r_visit}", 0.0, 50.0, 0.0, 0.05, key="c_visit")

        st.write("**Over/Under 2.5:**")
        c_over = st.number_input("Over 2.5", 0.0, 50.0, 0.0, 0.05, key="c_over")
        c_under = st.number_input("Under 2.5", 0.0, 50.0, 0.0, 0.05, key="c_under")

        st.write("**BTTS:**")
        c_btts_si = st.number_input("BTTS Si", 0.0, 50.0, 0.0, 0.05, key="c_btts_si")
        c_btts_no = st.number_input("BTTS No", 0.0, 50.0, 0.0, 0.05, key="c_btts_no")

    if st.button("ANALIZAR TODO", use_container_width=True, type="primary"):

        fa_l = r_gal / r_pl
        fd_l = r_grl / r_pv
        fa_v = r_gav / r_pv
        fd_v = r_grv / r_pl

        ge_l = fa_l * fd_v * r_pl
        ge_v = fa_v * fd_l * r_pv

        matriz = calcular_poisson(ge_l, ge_v)
        probs = obtener_probabilidades(matriz)

        st.markdown("---")
        st.subheader(f"⚽ {r_local} {ge_l:.2f} - {ge_v:.2f} {r_visit}")

        mercados = []
        if c_local > 0:
            mercados.append((f"Victoria {r_local}", probs['local'], c_local))
        if c_empate > 0:
            mercados.append(("Empate", probs['empate'], c_empate))
        if c_visit > 0:
            mercados.append((f"Victoria {r_visit}", probs['visitante'], c_visit))
        if c_over > 0:
            mercados.append(("Over 2.5", probs['over_2.5'], c_over))
        if c_under > 0:
            mercados.append(("Under 2.5", probs['under_2.5'], c_under))
        if c_btts_si > 0:
            mercados.append(("BTTS Si", probs['btts_si'], c_btts_si))
        if c_btts_no > 0:
            mercados.append(("BTTS No", probs['btts_no'], c_btts_no))

        if not mercados:
            st.warning("Ingresa al menos una cuota")
        else:
            resultados = []
            for nombre, prob, cuota in mercados:
                ev = calcular_ev(prob, cuota)
                kelly = calcular_kelly(prob, cuota)
                monto = min(r_bank * kelly, r_bank * 0.05) if ev > 0 else 0

                resultados.append({
                    'Mercado': nombre,
                    'Prob Modelo': f"{prob*100:.1f}%",
                    'Prob Casa': f"{(1/cuota)*100:.1f}%",
                    'Cuota': cuota,
                    'Cuota Justa': round(1/prob, 2),
                    'EV': round(ev, 4),
                    'Kelly': f"{kelly*100:.2f}%",
                    'Apostar': f"${monto:,.0f}",
                    'Resultado': 'VALOR ✅' if ev > 0 else 'NO ❌'
                })

            st.dataframe(pd.DataFrame(resultados), use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("Recomendaciones")

            for r in resultados:
                if 'VALOR' in r['Resultado']:
                    st.success(f"**{r['Mercado']}** - Apostar **{r['Apostar']}** | EV: {r['EV']}")
                else:
                    st.error(f"**{r['Mercado']}** - No apostar | EV: {r['EV']}")

            # Grafico EV
            fig = go.Figure(data=[go.Bar(
                x=[r['Mercado'] for r in resultados],
                y=[r['EV'] for r in resultados],
                marker_color=['#00ff88' if r['EV'] > 0 else '#ff4444' for r in resultados],
                text=[f"{r['EV']:+.4f}" for r in resultados],
                textposition='auto'
            )])
            fig.update_layout(title="Valor Esperado por Mercado", yaxis_title="EV", template="plotly_dark", height=400)
            fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
            st.plotly_chart(fig, use_container_width=True)


# ============================================
# CALCULADORA EV
# ============================================
elif pagina == "Calculadora EV":

    st.title("💰 Calculadora de Valor Esperado")
    st.info("La probabilidad sale del Analisis de Partido (Poisson). Ese porcentaje es tu probabilidad.")

    col1, col2 = st.columns(2)
    with col1:
        ev_prob = st.slider("Probabilidad de tu modelo (%)", 1, 99, 55)
    with col2:
        ev_cuota = st.number_input("Cuota decimal de la casa", 1.01, 50.0, 2.10, 0.05, key="ev_cuota")

    ev_prob_dec = ev_prob / 100

    if st.button("CALCULAR VALOR", use_container_width=True, type="primary"):

        prob_imp = 1 / ev_cuota
        ev = calcular_ev(ev_prob_dec, ev_cuota)
        cuota_justa = 1 / ev_prob_dec

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tu probabilidad", f"{ev_prob}%")
        col2.metric("Prob. casa", f"{prob_imp*100:.1f}%")
        col3.metric("Cuota justa", f"{cuota_justa:.2f}")
        col4.metric("Edge", f"{(ev_prob_dec - prob_imp)*100:.1f}%")

        st.markdown("---")

        if ev > 0:
            st.success(f"HAY VALOR | EV = {ev:+.4f} | Por cada $1.000 ganas ~${ev*1000:.0f}")
        else:
            st.error(f"NO HAY VALOR | EV = {ev:+.4f} | Por cada $1.000 pierdes ~${abs(ev)*1000:.0f}")

        fig = go.Figure(data=[go.Bar(
            x=['Tu Modelo', 'La Casa'],
            y=[ev_prob, prob_imp*100],
            marker_color=['#00ff88', '#ff4444'],
            text=[f"{ev_prob}%", f"{prob_imp*100:.1f}%"],
            textposition='auto'
        )])
        fig.update_layout(title="Tu probabilidad vs La casa", template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True)


# ============================================
# CALCULADORA KELLY
# ============================================
elif pagina == "Calculadora Kelly":

    st.title("📐 Calculadora Kelly")

    col1, col2 = st.columns(2)
    with col1:
        k_bank = st.number_input("Bankroll ($)", 1000, 999999999, 500000, 50000, key="k_bank")
        k_prob = st.slider("Probabilidad real (%)", 1, 99, 55, key="k_prob")
    with col2:
        k_cuota = st.number_input("Cuota decimal", 1.01, 50.0, 2.10, 0.05, key="k_cuota")
        k_frac = st.select_slider("Fraccion Kelly", [0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.0], 0.25)

    if st.button("CALCULAR KELLY", use_container_width=True, type="primary"):

        k_prob_dec = k_prob / 100
        ev = calcular_ev(k_prob_dec, k_cuota)
        b = k_cuota - 1
        q = 1 - k_prob_dec
        kelly_full = max((k_prob_dec * b - q) / b, 0)
        kelly_frac = kelly_full * k_frac
        monto = min(k_bank * kelly_frac, k_bank * 0.05)

        col1, col2, col3 = st.columns(3)
        col1.metric("Kelly Completo", f"{kelly_full*100:.2f}%")
        col2.metric(f"Kelly x{k_frac}", f"{kelly_frac*100:.2f}%")
        col3.metric("EV", f"{ev:+.4f}")

        if kelly_frac > 0:
            st.success(f"Apostar: ${monto:,.0f} | Ganancia potencial: ${monto * b:,.0f}")

            st.markdown("---")
            st.subheader("Simulacion de crecimiento (100 apuestas)")

            np.random.seed(42)
            bankroll_sim = k_bank
            historico = [bankroll_sim]

            for _ in range(100):
                apuesta = min(bankroll_sim * kelly_frac, bankroll_sim * 0.05)
                if np.random.random() < k_prob_dec:
                    bankroll_sim += apuesta * b
                else:
                    bankroll_sim -= apuesta
                historico.append(bankroll_sim)

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=historico, mode='lines', line=dict(color='#00ff88', width=2)))
            fig.add_hline(y=k_bank, line_dash="dash", line_color="white", opacity=0.3)
            fig.update_layout(title="Simulacion de bankroll", xaxis_title="Apuesta #", yaxis_title="Bankroll ($)", template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

            st.caption("Esta es UNA simulacion. Resultados reales varian.")
        else:
            st.error("Kelly = 0. No hay valor. NO APOSTAR.")


# ============================================
# OVERROUND
# ============================================
elif pagina == "Overround":

    st.title("🏦 Calculadora de Overround")

    n = st.radio("Tipo de mercado:", [2, 3], format_func=lambda x: f"{x} opciones")

    cuotas = []
    cols = st.columns(n)
    for i in range(n):
        with cols[i]:
            c = st.number_input(f"Cuota {i+1}", 1.01, 100.0, 2.0 + i*0.5, 0.05, key=f"ov_{i}")
            cuotas.append(c)

    if st.button("CALCULAR OVERROUND", use_container_width=True, type="primary"):

        suma = sum(1/c for c in cuotas)
        overround = (suma - 1) * 100

        col1, col2 = st.columns(2)
        col1.metric("Suma probabilidades", f"{suma*100:.2f}%")
        col2.metric("Margen de la casa", f"{overround:.2f}%")

        data = []
        for i, c in enumerate(cuotas):
            prob_real = (1/c) / suma
            data.append({
                'Cuota Original': c,
                'Prob Implicita': f"{(1/c)*100:.1f}%",
                'Prob Real': f"{prob_real*100:.1f}%",
                'Cuota Justa': round(1/prob_real, 2)
            })
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)


# ============================================
# REGISTRAR APUESTA
# ============================================
elif pagina == "Registrar Apuesta":

    st.title("📝 Registrar Apuesta")

    tab1, tab2, tab3 = st.tabs(["Nueva Apuesta", "Actualizar Resultado", "Historial"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            reg_partido = st.text_input("Partido", placeholder="Nacional vs Junior")
            reg_mercado = st.selectbox("Mercado", [
                "Victoria Local", "Empate", "Victoria Visitante",
                "Over 1.5", "Over 2.5", "Over 3.5",
                "Under 1.5", "Under 2.5", "Under 3.5",
                "BTTS Si", "BTTS No", "Otro"
            ])
        with col2:
            reg_cuota = st.number_input("Cuota", 1.01, 50.0, 2.00, 0.05, key="reg_cuota")
            reg_prob = st.number_input("Probabilidad modelo (0-1)", 0.01, 0.99, 0.55, 0.01, key="reg_prob")
            reg_monto = st.number_input("Monto ($)", 1000, 99999999, 10000, 1000, key="reg_monto")

        if st.button("REGISTRAR", use_container_width=True, type="primary"):
            ev = calcular_ev(reg_prob, reg_cuota)
            apuesta = {
                'id': len(st.session_state.historial) + 1,
                'fecha': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'partido': reg_partido,
                'mercado': reg_mercado,
                'cuota': reg_cuota,
                'prob': reg_prob,
                'ev': round(ev, 4),
                'monto': reg_monto,
                'resultado': 'Pendiente',
                'ganancia': 0
            }
            st.session_state.historial.append(apuesta)
            st.success(f"Apuesta #{apuesta['id']} registrada | EV: {ev:+.4f}")

    with tab2:
        pendientes = [a for a in st.session_state.historial if a['resultado'] == 'Pendiente']

        if not pendientes:
            st.info("No hay apuestas pendientes")
        else:
            for a in pendientes:
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**#{a['id']}** {a['partido']} | {a['mercado']} | {a['cuota']} | ${a['monto']:,}")
                with col2:
                    if st.button("Gano", key=f"g_{a['id']}"):
                        a['resultado'] = 'Ganada'
                        a['ganancia'] = a['monto'] * (a['cuota'] - 1)
                        st.rerun()
                with col3:
                    if st.button("Perdio", key=f"p_{a['id']}"):
                        a['resultado'] = 'Perdida'
                        a['ganancia'] = -a['monto']
                        st.rerun()

    with tab3:
        if not st.session_state.historial:
            st.info("No hay apuestas")
        else:
            st.dataframe(pd.DataFrame(st.session_state.historial), use_container_width=True, hide_index=True)


# ============================================
# ESTADISTICAS
# ============================================
elif pagina == "Estadisticas":

    st.title("📈 Estadisticas")

    resueltas = [a for a in st.session_state.historial if a['resultado'] in ['Ganada', 'Perdida']]

    if not resueltas:
        st.warning("No hay apuestas resueltas todavia.")
    else:
        total = len(resueltas)
        ganadas = len([a for a in resueltas if a['resultado'] == 'Ganada'])
        total_apostado = sum(a['monto'] for a in resueltas)
        ganancia_total = sum(a['ganancia'] for a in resueltas)
        win_rate = ganadas / total
        yield_pct = (ganancia_total / total_apostado * 100) if total_apostado > 0 else 0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total", total)
        col2.metric("Win Rate", f"{win_rate*100:.1f}%")
        col3.metric("Ganancia", f"${ganancia_total:+,.0f}")
        col4.metric("Yield", f"{yield_pct:+.2f}%")

        st.markdown("---")

        ganancias_acum = np.cumsum([a['ganancia'] for a in resueltas])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=ganancias_acum, mode='lines+markers',
            line=dict(color='#00ff88' if ganancias_acum[-1] >= 0 else '#ff4444', width=2)
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.3)
        fig.update_layout(title="Evolucion de ganancias", xaxis_title="Apuesta #", yaxis_title="Ganancia ($)", template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True)

        if total < 300:
            st.warning(f"Llevas {total} apuestas. Necesitas minimo 300 para validar tu modelo.")
