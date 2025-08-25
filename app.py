
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Dashboard E-commerce (Básico+)", page_icon="🛒", layout="wide")

@st.cache_data
def load_default():
    return pd.read_csv("data/ecommerce_customers.csv")

# Sidebar: perfil básico + upload de CSV
with st.sidebar:
    st.header("Seu Perfil")
    nome = st.text_input("Nome", "Seu Nome")
    titulo = st.text_input("Título/Objetivo", "Analista de Dados (Jr)")
    st.divider()
    st.header("Dados")
    up = st.file_uploader("Envie um CSV (opcional)", type=["csv"])
    df = pd.read_csv(up) if up is not None else load_default()
    st.caption("Sem CSV? Usando dataset de exemplo de e-commerce.")

st.title(f"Dashboard E-commerce — {nome}")
st.caption(titulo)

tabs = st.tabs(["🏠 Home", "🎓 Formação & Experiência", "🧰 Skills", "📈 Análise de Dados"])

# Home
with tabs[0]:
    st.markdown("""
    **Objetivo:** apresentar um exemplo simples de dashboard pessoal com uma análise de dados de e-commerce.
    Personalize os textos nas abas e troque o CSV na sidebar quando quiser analisar outro conjunto.
    """)
    st.write("Prévia dos dados:")
    st.dataframe(df.head(), use_container_width=True)

# Formação & Experiência
with tabs[1]:
    st.subheader("Formação")
    st.write("- Curso/Graduação — Instituição (Ano)\n- Cursos rápidos / Certificações (Ano)")
    st.subheader("Experiência")
    st.write("- Empresa X — Cargo (Período)\n  - 1–2 resultados/atividades\n- Empresa Y — Cargo (Período)")

# Skills
with tabs[2]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Hard Skills")
        st.write("- Python (Pandas, Plotly)\n- SQL\n- Estatística básica\n- BI (Power BI, Looker)")
    with col2:
        st.subheader("Soft Skills")
        st.write("- Comunicação\n- Organização\n- Trabalho em equipe\n- Curiosidade")

# Análise de Dados
with tabs[3]:
    st.subheader("1) Dados e tipos")
    dtype_df = pd.DataFrame({"coluna": df.columns, "dtype": [str(t) for t in df.dtypes]})
    st.dataframe(dtype_df, use_container_width=True)

    st.subheader("2) KPIs rápidos")
    colA, colB, colC = st.columns(3)
    revenue = float(df.get("revenue_12m", pd.Series([0])).sum())
    orders = int(df.get("orders_12m", pd.Series([0])).sum())
    aov = float(df.get("avg_order_value", pd.Series([np.nan])).mean())
    colA.metric("Receita total (12m)", f"R$ {revenue:,.2f}")
    colB.metric("Pedidos (12m)", f"{orders:,}")
    colC.metric("Ticket médio (AOV)", f"R$ {aov:,.2f}")

    st.subheader("3) Distribuição (histograma)")
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique()>1]
    if num_cols:
        sel = st.selectbox("Variável", num_cols, index=num_cols.index("revenue_12m") if "revenue_12m" in num_cols else 0)
        st.plotly_chart(px.histogram(df, x=sel, nbins=30, title=f"Distribuição de {sel}"), use_container_width=True)
    else:
        st.info("Não há variáveis numéricas suficientes para histograma.")

    st.subheader("4) Correlação (opcional)")
    if len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", title="Matriz de correlação"), use_container_width=True)
    else:
        st.caption("Adicione mais colunas numéricas para ver correlação.")

    st.subheader("5) IC e Teste de Hipótese (simples)")
    # Comparar receita entre promo_exposure = 1 vs 0 (se existir)
    if {"revenue_12m","promo_exposure"}.issubset(set(df.columns)):
        A = df.loc[df["promo_exposure"]==1, "revenue_12m"].dropna().values
        B = df.loc[df["promo_exposure"]==0, "revenue_12m"].dropna().values
        if len(A) > 1 and len(B) > 1:
            # Welch t-test + IC95% para diferença de médias
            import numpy as np
            def welch_ttest(x,y):
                x = np.array(x, dtype=float); y = np.array(y, dtype=float)
                mx, my = x.mean(), y.mean()
                vx, vy = x.var(ddof=1), y.var(ddof=1)
                se = np.sqrt(vx/len(x) + vy/len(y))
                t = (mx - my)/se if se>0 else np.nan
                from math import erf, sqrt
                p = 2*(1 - 0.5*(1+erf(abs(t)/np.sqrt(2)))) if np.isfinite(t) else np.nan
                return t, p, mx - my, se

            t, p, diff, se = welch_ttest(A,B)
            lo = diff - 1.96*se
            hi = diff + 1.96*se
            st.write(f"Comparação: **Receita (promo=1) vs (promo=0)**")
            st.write(f"t = {t:.3f} | p ≈ {p:.4f} | Diferença de médias = {diff:,.2f} | **IC95%**: [{lo:,.2f}, {hi:,.2f}]")
        else:
            st.caption("Dados insuficientes para comparar promo vs não promo.")
    else:
        st.caption("Para o teste, o dataset precisa ter as colunas 'revenue_12m' e 'promo_exposure'.")
