# streamlit_clusterability_app.py

import streamlit as st
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from scipy import stats
from sklearn.cluster import KMeans
from itertools import combinations
from math import comb
from sklearn.metrics import roc_curve, auc
from fpdf import FPDF  # pip install fpdf2
import io
import plotly.express as px
st.set_page_config(page_title="Graph Clusterability Lab", layout="wide")

@dataclass
class GraphSample:
    name: str
    G: nx.Graph
    model: str
    params: dict
    delta: float = field(default=None)
    p_value: float = field(default=None)
    ks: np.ndarray = field(default=None)
    sample_L: int = field(default=None)

# ───── Session state ─────
if "samples" not in st.session_state:
    st.session_state["samples"] = []
if "history" not in st.session_state:
    st.session_state["history"] = []

samples = st.session_state["samples"]
history = st.session_state["history"]

# ───── Sidebar: global settings ─────
st.sidebar.header("Настройки δ-теста")
sample_ratio = st.sidebar.slider("Доля выборки (sample_ratio)", 0.01, 0.5, 0.1, 0.01)
seed_global = st.sidebar.number_input("Глобальный seed (0 = рандом)", 0, step=1, value=0)

# ───── Sidebar: single graph generator ─────
st.sidebar.header("Генератор одного графа")
model = st.sidebar.selectbox("Модель", ["SBM", "ER"])
n = st.sidebar.slider("n (вершин)", 50, 1000, 300, 50)
if model == "SBM":
    k = st.sidebar.slider("k (кластеров)", 2, 8, 3)
    pin = st.sidebar.slider("p_in", 0.05, 1.0, 0.3, 0.05)
    pout = st.sidebar.slider("p_out", 0.0, 1.0, 0.05, 0.05)
else:
    p_er = st.sidebar.slider("p (ER)", 0.01, 1.0, 0.05, 0.01)

if st.sidebar.button("Добавить граф"):
    seed = None if seed_global == 0 else int(seed_global)
    if model == "SBM":
        sizes = [n // k] * k
        p_mat = [[pin if i == j else pout for j in range(k)] for i in range(k)]
        G = nx.stochastic_block_model(sizes, p_mat, seed=seed)
        for i, block in enumerate(G.graph["partition"]):
            for node in block:
                G.nodes[node]["cluster"] = i
        name = f"SBM n={n} k={k} pin={pin:.2f} pout={pout:.2f}"
        params = dict(n=n, k=k, pin=pin, pout=pout)
    else:
        G = nx.erdos_renyi_graph(n, p_er, seed=seed)
        nx.set_node_attributes(G, {v: 0 for v in G.nodes}, "cluster")
        name = f"ER n={n} p={p_er:.2f}"
        params = dict(n=n, p=p_er)
    samples.append(GraphSample(name, G, model, params))

# ───── Utility functions ─────
#@st.cache_data
def local_densities(G, sample_ratio):
    n = G.number_of_nodes()
    L = max(1, int(sample_ratio * n))
    roots = np.random.choice(list(G.nodes), size=L, replace=False)
    ks = []
    for v in roots:
        neigh = list(G.neighbors(v))
        if len(neigh) < 2:
            continue
        sub = G.subgraph(neigh)
        m = sub.number_of_edges()
        ks.append(2 * m / (len(neigh) * (len(neigh) - 1)))
    return np.array(ks), L

def delta_test(G, sample_ratio):
    n, m = G.number_of_nodes(), G.number_of_edges()
    K = 2 * m / (n * (n - 1)) if n > 1 else 0.0
    ks, L = local_densities(G, sample_ratio)
    k_bar = ks.mean() if ks.size else 0.0
    delta = (k_bar / K - 1) if K > 0 else 0.0
    p_val = stats.ttest_1samp(ks, K, alternative="greater")[1] if ks.size >= 2 else 1.0
    return delta, p_val, ks, L

@st.cache_data
def delta_test_cached(edges, sample_ratio):
    G = nx.Graph(); G.add_edges_from(edges)
    return delta_test(G, sample_ratio)

# ───── Alternative tests ─────
def kphi_test(G, k=2, phi=0.3):
    A = nx.to_numpy_array(G)
    vals, vecs = np.linalg.eigh(A)
    X = vecs[:, -k:]
    labels = KMeans(n_clusters=k, n_init=10).fit_predict(X)
    cut = vol = 0
    for u, v in G.edges():
        if labels[u] != labels[v]:
            cut += 1
    for cls in range(k):
        S = [v for v, l in enumerate(labels) if l == cls]
        vol += sum(dict(G.degree(S)).values())
    phi_hat = cut / vol if vol else 1.0
    return (phi_hat < phi), phi_hat

def triangle_test(G):
    n = G.number_of_nodes()
    E = G.number_of_edges()
    p = 2 * E / (n * (n - 1))
    tri = sum(nx.triangles(G).values()) / 3
    mu = comb(n, 3) * p**3
    var = comb(n, 3) * p**3 * (1 - p)**3
    t = (tri - mu) / np.sqrt(var + 1e-9)
    return t, tri

# ───── Main panel: tabs ─────
tab1, tab2, tab3, tab4 = st.tabs([
    "Набор графов", "Аналитика", "Исследование параметров", "История"
])

# Tab 1: Catalog (static matplotlib)
with tab1:
    st.subheader("1. Каталог графов")
    if not samples:
        st.info("Добавьте граф через боковую панель.")
    for idx, s in enumerate(samples):
        with st.expander(f"{idx+1}. {s.name}", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.json(s.params)
                st.markdown(f"- sample_ratio = **{sample_ratio:.2f}**")
                if s.delta is None:
                    if st.button(f"▶ Рассчитать δ [{idx}]", key=f"calc{idx}"):
                        d, pv, ks, L = delta_test_cached(tuple(s.G.edges()), sample_ratio)
                        s.delta, s.p_value, s.ks, s.sample_L = d, pv, ks, L
                        s.params.update(sample_ratio=sample_ratio, sample_L=L)
                        if not s.params.get("in_history"):
                            history.append({"Type":"Single", **s.params, "delta":d, "p_value":pv})
                            s.params["in_history"] = True
                if s.delta is not None:
                    st.markdown(f"**δ = {s.delta:.4f}**, p-value = {s.p_value:.4f}")
                    st.markdown(f"*L = {s.sample_L}*")
                    st.plotly_chart(px.histogram(s.ks, nbins=20, title="κ-распределение"), use_container_width=True)
                    ok, ph = kphi_test(s.G)
                    ttri, _ = triangle_test(s.G)
                    st.markdown(f"• κ-φ: φ̂ = {ph:.3f} → {'YES' if ok else 'NO'}  • tri-t = {ttri:.2f}")
            with c2:
                st.markdown("**Статическая визуализация**")
                fig, ax = plt.subplots(figsize=(4,4))
                pos = nx.spring_layout(s.G, seed=seed_global or None)
                colors = [d.get("cluster",0) for _,d in s.G.nodes(data=True)]
                nx.draw_networkx_nodes(s.G, pos, node_size=50, node_color=colors, cmap=plt.cm.tab10, ax=ax)
                nx.draw_networkx_edges(s.G, pos, alpha=0.3, ax=ax)
                ax.axis("off")
                st.pyplot(fig)

# Tab 2: Analytics
with tab2:
    st.subheader("2. Сводная аналитика")
    if samples:
        df = pd.DataFrame([{
            "name": s.name, "model": s.model, **s.params,
            "delta": s.delta, "p_value": s.p_value
        } for s in samples])
        st.dataframe(df, use_container_width=True)
        sbm = df[df.model=="SBM"]
        if not sbm.empty:
            sbm["diff"] = sbm.pin - sbm.pout
            st.plotly_chart(px.scatter(
                sbm, x="diff", y="delta", color="delta",
                title="δ vs Δp", color_continuous_scale="Plasma"
            ), use_container_width=True)
            hm_d = sbm.pivot(index="pin", columns="pout", values="delta")
            hm_p = sbm.pivot(index="pin", columns="pout", values="p_value")
            st.plotly_chart(px.imshow(hm_d, text_auto=".2f", title="Heatmap δ"), use_container_width=True)
            st.plotly_chart(px.imshow(hm_p, text_auto=".2f", title="Heatmap p-value"), use_container_width=True)
        buf = io.StringIO(); df.to_csv(buf, index=False)
        st.download_button("📥 Скачать CSV", buf.getvalue(), "metrics.csv")
    else:
        st.info("Нет данных")

# Tab 3: Parameter sweep
with tab3:
    st.subheader("3. Исследование параметров")
    model3 = st.selectbox("Модель", ["SBM","ER"], key="m3")
    n3 = st.number_input("n (вершин)", 50, 2000, 500, step=50, key="n3")
    sr3 = st.slider("sample_ratio", 0.01, 0.5, sample_ratio, 0.01, key="sr3")
    reps = st.slider("Повторы", 1, 20, 5, key="r3")

    # sweep over k also
    if model3=="SBM":
        k_range = st.slider("Диапазон k (кластеров)", 2, 10, (2,4), 1, key="krange")
        k_vals = list(range(k_range[0], k_range[1]+1))
        pr = st.slider("p_in range", 0.0, 1.0, (0.1,0.5), 0.01, key="pr")
        ps = st.number_input("p_in step", 0.01, pr[1]-pr[0] or 1.0, 0.05, 0.01, key="ps")
        orng = st.slider("p_out range", 0.0, 1.0, (0.0,0.2), 0.01, key="orng")
        os_ = st.number_input("p_out step", 0.01, orng[1]-orng[0] or 1.0, 0.05, 0.01, key="os")
        pin_vals  = np.arange(pr[0], pr[1]+1e-8, ps)
        pout_vals = np.arange(orng[0], orng[1]+1e-8, os_)
        total = len(k_vals)*len(pin_vals)*len(pout_vals)*reps
    else:
        rg = st.slider("p range", 0.0, 1.0, (0.01,0.1), 0.01, key="rg")
        step = st.number_input("p step", 0.01, rg[1]-rg[0] or 1.0, 0.01, 0.01, key="step")
        p_vals = np.arange(rg[0], rg[1]+1e-8, step)
        total = len(p_vals)*reps

    st.markdown(f"Всего графов: **{total}**")
    if st.button("▶ Run sweep"):
        with st.spinner("Running sweep…"):
            results=[]
            if model3=="SBM":
                for k3 in k_vals:
                    for pin3 in pin_vals:
                        for pout3 in pout_vals:
                            ds, psv = [], []
                            for _ in range(reps):
                                sd = None if seed_global==0 else int(seed_global)
                                G = nx.stochastic_block_model(
                                    [n3//k3]*k3,
                                    [[pin3 if i==j else pout3 for j in range(k3)] for i in range(k3)],
                                    seed=sd
                                )
                                d,pv,_,_ = delta_test_cached(tuple(G.edges()), sr3)
                                ds.append(d); psv.append(pv)
                            results.append({
                                "k": k3,
                                "pin": pin3, "pout": pout3,
                                "δ": np.mean(ds),   "σδ": np.std(ds),
                                "p̄": np.mean(psv), "σp": np.std(psv)
                            })
                df_res = pd.DataFrame(results)
                history.append({
                    "Type":"Sweep","model":model3,"n":n3,
                    "k_range":k_range,
                    "p_in_range":pr,"p_in_step":ps,
                    "p_out_range":orng,"p_out_step":os_,
                    "sample_ratio":sr3,"reps":reps
                })
                # facet-heatmap по k
                fig = px.density_heatmap(
                    df_res, x="pout", y="pin", z="δ",
                    facet_col="k", facet_col_wrap=2,
                    labels={"pout":"p_out","pin":"p_in","δ":"δ"},
                    title="Heatmap δ по (p_in,p_out) для разных k"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                results=[]
                for p_ in p_vals:
                    ds, psv = [], []
                    for _ in range(reps):
                        sd = None if seed_global==0 else int(seed_global)
                        G = nx.erdos_renyi_graph(n3, p_, seed=sd)
                        d,pv,_,_ = delta_test_cached(tuple(G.edges()), sr3)
                        ds.append(d); psv.append(pv)
                    results.append({
                        "p": p_, "δ": np.mean(ds), "σδ": np.std(ds),
                        "p̄": np.mean(psv), "σp": np.std(psv)
                    })
                df_res = pd.DataFrame(results)
                history.append({
                    "Type":"Sweep","model":model3,"n":n3,
                    "p_range":rg,"p_step":step,
                    "sample_ratio":sr3,"reps":reps
                })
                st.line_chart(df_res.set_index("p")[["δ","p̄"]])
            st.dataframe(df_res, use_container_width=True)
            buf = io.StringIO(); df_res.to_csv(buf, index=False)
            st.download_button("📥 CSV", buf.getvalue(), "sweep.csv")
        # ROC
        if st.checkbox("Show ROC δ-test"):
            labels=[]; scores=[]
            N=100
            for _ in range(N):
                Gs = nx.stochastic_block_model(
                    [n3//k_vals[0]]*k_vals[0],
                    [[0.8 if i==j else 0.2 for j in range(k_vals[0])] for i in range(k_vals[0])])
                Ge = nx.erdos_renyi_graph(n3, 0.5)
                for g,l in [(Gs,1),(Ge,0)]:
                    d,_,_,_ = delta_test_cached(tuple(g.edges()), sr3)
                    labels.append(l); scores.append(d)
            fpr,tpr,_ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)
            fig = px.area(x=fpr, y=tpr, title=f"ROC AUC={roc_auc:.3f}",
                          labels={"x":"FPR","y":"TPR"})
            st.plotly_chart(fig, use_container_width=True)

# Tab 4: history & PDF
with tab4:
    st.subheader("4. История прогонов")
    if history:
        dfh = pd.DataFrame(history)
        st.dataframe(dfh, use_container_width=True)
        buf2 = io.StringIO(); dfh.to_csv(buf2, index=False)
        st.download_button("📥 CSV History", buf2.getvalue(), "history.csv")
        up = st.file_uploader("⬆️ Load history CSV", type="csv")
        if up:
            st.session_state["history"] = pd.read_csv(up).to_dict("records")
            st.success("History loaded")
        if st.button("🖨️ Generate PDF report"):
            pdf = FPDF()
            pdf.set_auto_page_break(True, margin=15)
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 10, "History", ln=1)
            pdf.set_font("Helvetica", "", 8)
            for col in dfh.columns:
                pdf.cell(30, 6, str(col), 1, 0)
            pdf.ln(6)
            for _, row in dfh.iterrows():
                for v in row:
                    pdf.cell(30, 6, str(v)[:28], 1, 0)
                pdf.ln(6)
            fname = "report.pdf"
            pdf.output(fname)
            st.success(f"{fname} generated")
            with open(fname, "rb") as f:
                st.download_button("📥 PDF Report", f.read(),
                                   file_name=fname, mime="application/pdf")
    else:
        st.info("Нет истории")
