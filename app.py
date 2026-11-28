"""Interactive Monte Carlo & Queueing Simulator (AIU Performance Evaluation)."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
S4_DIR = HERE if (HERE / "sheet4_sim.py").exists() else HERE.parent / "4_Solutions" / "Sheet4"
sys.path.insert(0, str(S4_DIR))
import sheet4_sim as S  # noqa: E402

INDIGO, COBALT, SLATE, INK = "#1E3A8A", "#2563EB", "#475569", "#0F172A"
EMERALD, EMERALD_FILL = "#059669", "rgba(5, 150, 105, 0.12)"
CORAL, GRID = "#E11D48", "#E2E8F0"
T95 = {5: 2.7764, 10: 2.2622, 15: 2.1448, 30: 2.0452}
VIEWS = ["1 · Monte Carlo", "2 · Q1 M/M/1", "3 · Q2 Scheduling", "4 · Q3 M/M/1/K", "5 · Q4 Multi-Server & Erlang-B"]
CSS = """<style>
:root, .stApp { color-scheme: light !important; background-color: #F8FAFC !important; color: #0F172A !important; }
header[data-testid="stHeader"] { height: 2.25rem !important; background: transparent !important; color: #0F172A !important; }
[data-testid="stToolbar"] { top: 0.25rem !important; right: 0.75rem !important; }
[data-testid="stSidebar"] { background-color: #F1F5F9 !important; border-right: 1px solid #E2E8F0; color: #0F172A !important; }
[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div { padding-top: 2.2rem !important; }
h1, h2, h3, h4, .stMarkdown p, .stMarkdown li, label p, [data-testid="stWidgetLabel"] p { color: #0F172A !important; }
.block-container { padding-top: 2.6rem !important; padding-bottom: 1.4rem !important; padding-left: 2.2rem !important; padding-right: 2.2rem !important; max-width: 1360px; }
/* Hero header */
.aiu-hero { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 0.5rem;
  padding: 0.2rem 0 0.75rem 0; margin-bottom: 0.7rem; border-bottom: 2px solid #E2E8F0; }
.aiu-title { font-size: 1.65rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em; line-height: 1.25; margin: 0; }
.aiu-sub { font-size: 0.88rem; font-weight: 600; color: #1E3A8A; background: #EFF6FF; border: 1px solid #BFDBFE;
  padding: 0.22rem 0.65rem; border-radius: 999px; }
/* Inputs, selectboxes, number inputs & dropdowns forced clean light surface */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background-color: #FFFFFF !important; color: #0F172A !important; border-color: #CBD5E1 !important;
}
[data-baseweb="input"] input, [data-baseweb="select"] span, [data-baseweb="select"] div {
  color: #0F172A !important; -webkit-text-fill-color: #0F172A !important;
}
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background-color: #FFFFFF !important; color: #0F172A !important; }
[data-baseweb="menu"] li { color: #0F172A !important; }
[data-baseweb="menu"] li:hover { background-color: #EFF6FF !important; }
[data-testid="stNumberInput"] button { background-color: #F8FAFC !important; color: #0F172A !important; border-color: #CBD5E1 !important; }
/* Clean HTML table (no index column, immune to dark mode) */
.clean-tbl { width: 100%; border-collapse: collapse; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
  overflow: hidden; font-size: 0.86rem; color: #0F172A; margin-top: 0.4rem; }
.clean-tbl th { background: #F1F5F9; color: #334155; font-weight: 700; text-align: right; padding: 0.55rem 0.65rem;
  border-bottom: 1px solid #E2E8F0; white-space: nowrap; }
.clean-tbl th:first-child, .clean-tbl td:first-child { text-align: center; font-weight: 700; }
.clean-tbl td { padding: 0.55rem 0.65rem; text-align: right; border-bottom: 1px solid #F1F5F9; font-variant-numeric: tabular-nums; }
.clean-tbl tr:last-child td { border-bottom: none; }
/* KPI cards */
[data-testid="stMetric"] { background: #FFFFFF !important; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.72rem 0.92rem;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05); }
[data-testid="stMetricLabel"] p { color: #475569 !important; font-size: 0.78rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div { color: #0F172A !important; font-size: 1.35rem !important; font-weight: 700 !important; }
/* Navigation pills */
[data-testid="stBaseButton-segmented_control"] { background: #FFFFFF !important; color: #0F172A !important; border: 1px solid #E2E8F0 !important;
  font-weight: 600 !important; border-radius: 8px !important; }
[data-testid="stBaseButton-segmented_control"] p { color: #0F172A !important; }
[data-testid="stBaseButton-segmented_controlActive"] { background: #1E3A8A !important; border-color: #1E3A8A !important;
  border-radius: 8px !important; font-weight: 600 !important; }
[data-testid="stBaseButton-segmented_controlActive"] p, [data-testid="stBaseButton-segmented_controlActive"] span { color: #FFFFFF !important; }
</style>"""


@st.cache_data
def load_json(path_str: str):
    return json.loads(Path(path_str).read_text())


def fig_clean(fig: go.Figure, title: str = "", h: int = 365) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK), x=0.0, y=0.96, yanchor="top"),
        height=h, margin=dict(l=52, r=18, t=76, b=40), uirevision="keep",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF", font=dict(color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(color=SLATE)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(color=INK)),
    )
    ax = dict(gridcolor=GRID, linecolor="#CBD5E1", tickfont=dict(color=SLATE), title_font=dict(color=INK), zeroline=False)
    fig.update_xaxes(**ax); fig.update_yaxes(**ax)
    return fig


def mc_eval(problem: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    if problem.startswith("Q2"):
        x, y = rng.uniform(-1, 7, n), rng.uniform(-6, 2, n)
        hit = (x - 3) ** 2 + (y + 2) ** 2 <= 16
        return 64.0 * hit.mean(), 16.0 * math.pi, (x, y, hit)
    if problem.startswith("Q3"):
        x, y = rng.random(n), rng.random(n)
        hit = y <= np.exp(-x * x)
        return float(hit.mean()), 0.746824132812427, (x, y, hit)
    if problem.startswith("Q4"):
        return float((rng.random(n) <= 2.0 / 3.0).mean()), 2.0 / 3.0, None
    h = (rng.random((n, 3)) <= 0.5).sum(axis=1)
    return float((h == 2).mean()), 0.375, float(h.mean())


@st.cache_data(show_spinner=False)
def mc_convergence(problem: str, seed: int):
    ns = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 200_000]
    return ns, [abs(mc_eval(problem, n, seed)[0] - mc_eval(problem, n, seed)[1]) for n in ns]


@st.cache_data(show_spinner=False)
def sim_rep(kind: str, params: tuple, R: int, N: int, warm: int, seed: int):
    fn_map = {
        "q1": lambda: S.mm1_fcfs(*params, N=N, warm=warm), "rr": lambda: S.mm1_rr(*params, N=N, warm=warm),
        "fcfs_r": lambda: S.mm1_fcfs_r(*params, N=N, warm=warm), "sptf": lambda: S.mm1_sptf(*params, N=N, warm=warm),
        "srptf": lambda: S.mm1_srptf(*params, N=N, warm=warm), "mm1k": lambda: S.mm1k(*params, N=N, warm=warm),
        "mmm": lambda: S.mmm(*params, N=N, warm=warm), "sep": lambda: S.m_separate(*params, N=N, warm=warm),
    }
    return S.replicate(fn_map[kind], R=R, seed=seed, t_crit=T95.get(R, 2.0452))


def kpis(items):
    for col, args in zip(st.columns(len(items)), items):
        col.metric(*args[:2], delta=args[2] if len(args) > 2 else None, delta_color=args[3] if len(args) > 3 else "off")


@st.fragment
def render_tab_mc(seed: int):
    c1, c2 = st.columns([2, 1])
    prob = c1.selectbox("Sheet 2 Problem", ["Q2: Circle Area (8x8 Box)", "Q3: Integral exp(-x^2)", "Q4: Biased Coin (P=2/3)", "Q5: Three Fair Tosses"])
    n = c2.select_slider("Samples (n)", [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 200_000], value=10_000)
    est, exact, extra = mc_eval(prob, n, seed)
    err = abs(est - exact)
    kpis([
        ("P(2 Heads) Sim", f"{est:.4f}", f"{est - exact:+.4f} vs 0.3750") if prob.startswith("Q5") else ("Monte Carlo Est.", f"{est:.5f}", f"{est - exact:+.5f} vs exact"),
        ("E[Heads] Sim", f"{extra:.4f}", f"{extra - 1.5:+.4f} vs 1.5000") if prob.startswith("Q5") else ("Exact Value", f"{exact:.5f}", "analytical baseline"),
        ("Absolute Error", f"{err:.5f}", f"{100 * err / exact:.3f}% rel", "inverse"),
        ("Samples (n)", f"{n:,}", f"seed = {seed}"),
    ])

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        if prob.startswith("Q2") or prob.startswith("Q3"):
            x, y, hit = extra
            k = min(n, 3500)
            xk, yk, hk = x[:k], y[:k], hit[:k]
            fig.add_trace(go.Scattergl(x=xk[hk], y=yk[hk], mode="markers", name="Hit", marker=dict(size=4, color=EMERALD, opacity=0.75)))
            fig.add_trace(go.Scattergl(x=xk[~hk], y=yk[~hk], mode="markers", name="Miss", marker=dict(size=4, color=CORAL, opacity=0.65)))
            if prob.startswith("Q2"):
                th = np.linspace(0, 2 * np.pi, 200)
                fig.add_trace(go.Scatter(x=3 + 4 * np.cos(th), y=-2 + 4 * np.sin(th), mode="lines", name="Circle r=4", line=dict(color=INDIGO, width=2.2)))
                fig.update_xaxes(range=[-1.2, 7.2]); fig.update_yaxes(range=[-6.2, 2.2], scaleanchor="x", scaleratio=1)
            else:
                xs = np.linspace(0, 1, 150)
                fig.add_trace(go.Scatter(x=xs, y=np.exp(-xs * xs), mode="lines", name="exp(-x^2)", line=dict(color=INDIGO, width=2.3)))
            st.plotly_chart(fig_clean(fig, f"Hit-or-Miss Sample (showing {k:,} of {n:,})"), use_container_width=True)
        else:
            cats = ["P(H)", "P(T)"] if prob.startswith("Q4") else ["P(2 Heads)", "E[Heads]/3"]
            sim_v = [est, 1 - est] if prob.startswith("Q4") else [est, extra / 3.0]
            ex_v = [exact, 1 - exact] if prob.startswith("Q4") else [exact, 0.5]
            fig.add_trace(go.Bar(name="Simulated", x=cats, y=sim_v, marker_color=COBALT, text=[f"{v:.4f}" for v in sim_v], textposition="outside"))
            fig.add_trace(go.Bar(name="Exact", x=cats, y=ex_v, marker_color=EMERALD, text=[f"{v:.4f}" for v in ex_v], textposition="outside"))
            fig.update_layout(barmode="group")
            st.plotly_chart(fig_clean(fig, "Simulated vs Exact"), use_container_width=True)
    with right:
        ns, errs = mc_convergence(prob, seed)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ns, y=errs, mode="lines+markers", name="|Estimate - Exact|", line=dict(color=INDIGO, width=2.4), fill="tozeroy", fillcolor=EMERALD_FILL))
        fig2.add_trace(go.Scatter(x=ns, y=[max(errs[0], 1e-3) * math.sqrt(ns[0] / m) for m in ns], mode="lines", name="O(1/sqrt(n)) slope", line=dict(color=CORAL, dash="dash", width=1.9)))
        fig2.update_xaxes(type="log", title="n (samples)", dtick=1)
        fig2.update_yaxes(type="log", title="Absolute Error", dtick=1)
        st.plotly_chart(fig_clean(fig2, "1 / sqrt(n) Error Decay (Log-Log)"), use_container_width=True)


@st.fragment
def render_tab_q1(exact_mode: bool, R: int, N: int, warm: int, seed: int, res: dict):
    c1, c2 = st.columns(2)
    mu = c1.slider("Service rate mu (jobs/s)", 5.0, 20.0, 10.0, 0.5)
    lam = c2.slider("Arrival rate lambda (jobs/s)", 1.0, 19.5, 7.0, 0.5)
    rho = lam / mu
    if rho >= 1.0:
        st.error(f"Unstable system: rho = lambda/mu = {rho:.2f} >= 1. Waiting time grows without bound.")
        return

    use_json = exact_mode and abs(mu - 10.0) < 1e-9
    base = [4.0, 7.0, 9.0] if use_json else [round(f * mu, 2) for f in (0.2, 0.4, 0.7, 0.9)]
    pts = [p for p in sorted({*base, lam}) if p < mu]
    data = [res["Q1"][str(int(l))] if (use_json and l in (4.0, 7.0, 9.0)) else sim_rep("q1", (l, mu), R, N, warm, seed) for l in pts]
    cur = data[pts.index(lam)]
    th_del, th_all = 1.0 / (mu - lam), rho / (mu - lam)
    kpis([
        ("Utilization rho", f"{rho:.3f}", f"mu - lam = {mu - lam:.1f}/s"),
        ("Tw (Delayed)", f"{cur['Tw_delayed'][0]:.4f} s", f"{cur['Tw_delayed'][0] - th_del:+.4f} vs {th_del:.4f}s"),
        ("Tw (All Jobs)", f"{cur['Tw_all'][0]:.4f} s", f"{cur['Tw_all'][0] - th_all:+.4f} vs {th_all:.4f}s"),
        ("95% CI Half-Width", f"+/- {cur['Tw_delayed'][1]:.4f} s", f"R = {R}, N = {N:,}"),
    ])

    xs = np.linspace(0.5, 0.94 * mu, 80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=1.0 / (mu - xs), mode="lines", name="Theory 1/(mu-lam)", line=dict(color=INDIGO, width=2.4)))
    fig.add_trace(go.Scatter(x=xs, y=(xs / mu) / (mu - xs), mode="lines", name="Theory Tw(all)", line=dict(color=SLATE, dash="dash", width=1.8)))
    fig.add_trace(go.Scatter(x=pts, y=[d["Tw_delayed"][0] for d in data], error_y=dict(type="data", array=[d["Tw_delayed"][1] for d in data]), mode="markers", name="Sim Tw(delayed)", marker=dict(color=CORAL, size=9)))
    fig.add_trace(go.Scatter(x=pts, y=[d["Tw_all"][0] for d in data], error_y=dict(type="data", array=[d["Tw_all"][1] for d in data]), mode="markers", name="Sim Tw(all)", marker=dict(color=EMERALD, size=8, symbol="diamond")))
    fig.add_vline(x=lam, line_dash="dot", line_color=COBALT)
    fig.update_xaxes(title="Arrival rate lambda"); fig.update_yaxes(title="Mean waiting time (s)")
    st.plotly_chart(fig_clean(fig, "M/M/1 Hockey-Stick Scaling: 1 / (mu - lambda)", h=365), use_container_width=True)


@st.fragment
def render_tab_q2(exact_mode: bool, R: int, N: int, warm: int, seed: int, res: dict, gantt: dict):
    lam, mu, qs = 4.0, 10.0, [0.01, 0.05, 0.1, 0.15, 0.2]
    q = st.select_slider("Round Robin Quantum q (s)", qs, value=0.05)

    fc = res["Q2_fcfs"] if exact_mode else sim_rep("fcfs_r", (lam, mu), R, N, warm, seed)
    sp = res["Q2_sptf"] if exact_mode else sim_rep("sptf", (lam, mu), R, N, warm, seed)
    sr = res["Q2_srptf"] if exact_mode else sim_rep("srptf", (lam, mu), R, N, warm, seed)
    rr_rows = {qv: (res["Q2_rr"][str(qv)] if exact_mode else sim_rep("rr", (lam, mu, qv), R, N, warm, seed)) for qv in qs}
    cur_rr = rr_rows[q]

    kpis([
        (f"RR Mean R (q={q})", f"{cur_rr['R'][0]:.4f} s", f"{cur_rr['R'][0] - fc['R'][0]:+.4f} vs FCFS", "inverse"),
        ("RR Short (s<0.05)", f"{cur_rr['R_short'][0]:.4f} s", f"{100*(cur_rr['R_short'][0]/fc['R_short'][0]-1):+.1f}% vs FCFS", "inverse"),
        ("SRPTF Mean R", f"{sr['R'][0]:.4f} s", f"{100*(sr['R'][0]/fc['R'][0]-1):+.1f}% vs FCFS", "inverse"),
        ("FCFS Baseline R", f"{fc['R'][0]:.4f} s", f"SPTF: {sp['R'][0]:.4f} s"),
    ])

    left, right = st.columns(2)
    with left:
        fig_rr = go.Figure()
        for name, k, col in [("Mean R (RR)", "R", INDIGO), ("Short (s<0.05)", "R_short", EMERALD), ("Long (s>0.3)", "R_long", CORAL)]:
            fig_rr.add_trace(go.Scatter(x=qs, y=[rr_rows[v][k][0] for v in qs], mode="lines+markers", name=name, line=dict(color=col, width=2.3)))
        fig_rr.add_hline(y=fc["R"][0], line_dash="dot", line_color=SLATE, annotation_text=f"FCFS R={fc['R'][0]:.3f}")
        fig_rr.add_vline(x=q, line_dash="dot", line_color=COBALT)
        fig_rr.update_xaxes(title="Quantum q (s)"); fig_rr.update_yaxes(title="Mean Response Time R (s)")
        st.plotly_chart(fig_clean(fig_rr, f"Round Robin vs Quantum (q={q}: long={cur_rr['R_long'][0]:.3f}s)"), use_container_width=True)

    with right:
        algs, rows = ["FCFS", "SPTF", "SRPTF"], [fc, sp, sr]
        fig_cmp = go.Figure()
        for label, key, col in [("Mean R", "R", INDIGO), ("Short (s<0.05)", "R_short", EMERALD), ("Long (s>0.3)", "R_long", CORAL)]:
            vals = [r[key][0] for r in rows]
            fig_cmp.add_trace(go.Bar(name=label, x=algs, y=vals, marker_color=col, text=[f"{v:.3f}" for v in vals], textposition="outside"))
        fig_cmp.update_layout(barmode="group")
        fig_cmp.update_yaxes(title="Mean Response Time (s)", range=[0, max(r["R_long"][0] for r in rows) * 1.16])
        st.plotly_chart(fig_clean(fig_cmp, "FCFS vs SPTF vs SRPTF (lam=4, mu=10)"), use_container_width=True)

    t0, jobs = gantt["t0"], gantt["jobs"]
    jnum = {round(j[0], 9): (i + 1, j[1]) for i, j in enumerate(jobs)}
    fig_g = go.Figure()
    for lane in ("fcfs", "srptf"):
        for a, b, arr_t, _ in gantt[lane]:
            idx, svc = jnum[round(arr_t, 9)]
            col = CORAL if svc > 0.3 else (EMERALD if svc < 0.05 else COBALT)
            fig_g.add_trace(go.Bar(
                x=[b - a], y=[lane.upper()], base=a - t0, orientation="h", showlegend=False,
                marker=dict(color=col, line=dict(color="#FFFFFF", width=1)), text=f"J{idx}", textposition="inside",
                insidetextanchor="middle", hovertemplate=f"{lane.upper()} J{idx}: svc={svc:.3f}s, [{a-t0:.3f}, {b-t0:.3f}]<extra></extra>",
            ))
    gm_f, gm_s = sum(gantt["R_fcfs"].values()) / len(jobs), sum(gantt["R_srptf"].values()) / len(jobs)
    fig_g.update_layout(barmode="overlay")
    fig_g.update_xaxes(title="Busy-period time t - t0 (s)"); fig_g.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_clean(fig_g, f"7-Job Busy-Period Trace (Seed 42): FCFS R={gm_f:.3f}s vs SRPTF R={gm_s:.3f}s ({len(gantt['srptf'])-len(jobs)} preemptions)", h=225), use_container_width=True)


@st.fragment
def render_tab_q3(exact_mode: bool, R: int, N: int, warm: int, seed: int, res: dict):
    c1, c2, c3 = st.columns(3)
    lam = c1.slider("Arrival rate lambda (pkt/s)", 50, 250, 125, 5)
    ts_ms = c2.slider("Mean service Ts (ms)", 1.0, 5.0, 2.0, 0.5)
    K = c3.slider("System capacity K (packets)", 1, 10, 2, 1)
    Ts, n_q3 = ts_ms / 1000.0, (max(N, 25_000) if exact_mode else max(N, 12_000))

    rows = []
    for kv in sorted({2, 4, K}):
        use_j = exact_mode and lam == 125 and abs(ts_ms - 2.0) < 1e-9 and str(kv) in res["Q3"]
        sim = res["Q3"][str(kv)] if use_j else sim_rep("mm1k", (lam, Ts, kv), R, n_q3, warm, seed)
        rows.append((kv, sim, S.mm1k_theory(lam, Ts, kv)))

    cur_sim, cur_th = next((s, t) for kv, s, t in rows if kv == K)
    kpis([
        (f"Intensity rho_hat (K={K})", f"{lam * Ts:.3f}", f"lam={lam}/s, Ts={ts_ms:.1f}ms"),
        ("Blocking P_loss", f"{100*cur_sim['P_loss'][0]:.3f}%", f"{100*(cur_sim['P_loss'][0]-cur_th['P_loss']):+.3f}% vs theory"),
        ("Packet Loss Rate", f"{cur_sim['loss_rate'][0]:.2f} pkt/s", f"{cur_sim['loss_rate'][0]-cur_th['loss_rate']:+.2f} vs {cur_th['loss_rate']:.2f}"),
        ("Mean Response R", f"{1000*cur_sim['R'][0]:.3f} ms", f"{1000*(cur_sim['R'][0]-cur_th['R']):+.3f} ms vs theory"),
    ])

    left, right = st.columns(2)
    with left:
        fig, x_lbl = go.Figure(), [f"K={kv}" for kv, _, _ in rows]
        fig.add_trace(go.Bar(name="Sim P_loss (%)", x=x_lbl, y=[100 * s["P_loss"][0] for _, s, _ in rows], marker_color=CORAL, text=[f"{100*s['P_loss'][0]:.2f}%" for _, s, _ in rows], textposition="outside"))
        fig.add_trace(go.Bar(name="Theory P_loss (%)", x=x_lbl, y=[100 * t["P_loss"] for _, _, t in rows], marker_color=INDIGO, text=[f"{100*t['P_loss']:.2f}%" for _, _, t in rows], textposition="outside"))
        max_p = max(max(100 * s["P_loss"][0], 100 * t["P_loss"]) for _, s, t in rows)
        fig.update_layout(barmode="group"); fig.update_yaxes(title="Packet Loss Probability (%)", range=[0, max(max_p * 1.22, 0.5)])
        st.plotly_chart(fig_clean(fig, "M/M/1/K Loss Probability: Sim vs Lecture 6 Formula"), use_container_width=True)
    with right:
        st.markdown("**Simulated vs. Lecture 6 Formulas**")
        trs = "".join(
            f"<tr><td>{kv}</td><td>{100*s['P_loss'][0]:.3f} &plusmn; {100*s['P_loss'][1]:.3f}%</td>"
            f"<td>{100*t['P_loss']:.3f}%</td><td>{s['loss_rate'][0]:.2f}</td><td>{t['loss_rate']:.2f}</td>"
            f"<td>{1000*s['R'][0]:.3f}</td><td>{1000*t['R']:.3f}</td></tr>"
            for kv, s, t in rows
        )
        st.markdown(
            "<table class='clean-tbl'><thead><tr><th>K</th><th>Sim Loss</th><th>Th. Loss</th>"
            "<th>Sim/s</th><th>Th./s</th><th>Sim R (ms)</th><th>Th. R (ms)</th></tr></thead>"
            f"<tbody>{trs}</tbody></table>",
            unsafe_allow_html=True,
        )


@st.fragment
def render_tab_q4(exact_mode: bool, R: int, N: int, warm: int, seed: int, res: dict):
    left, right = st.columns(2)
    with left:
        st.subheader("M/M/m Shared vs m x M/M/1")
        c1, c2, c3 = st.columns(3)
        m = c1.slider("Servers m", 2, 8, 4, 1)
        lam = c2.slider("Arrival lam", 5, 50, 20, 1)
        mu = c3.slider("Rate mu", 5, 20, 10, 1)
        if lam >= m * mu:
            st.error(f"Unstable: lam={lam} >= m*mu={m*mu}")
        else:
            use_j = exact_mode and (m, lam, mu) == (4, 20, 10)
            s_mmm = res["Q4_mmm"] if use_j else sim_rep("mmm", (lam, mu, m), R, N, warm, seed)
            s_sep = res["Q4_sep"] if use_j else sim_rep("sep", (lam, mu, m), R, N, warm, seed)
            th_mmm, gain = S.mmm_theory(lam, mu, m), 100 * (1 - s_mmm["R"][0] / s_sep["R"][0])
            kpis([("M/M/m Shared R", f"{s_mmm['R'][0]:.4f} s", f"-{gain:.1f}% vs {m}x M/M/1", "inverse"),
                  ("M/M/m Theory R", f"{th_mmm:.4f} s", f"rho = {lam/(m*mu):.2f}")])
            fig = go.Figure(go.Bar(
                x=["M/M/m Sim", "M/M/m Theory", f"{m}x M/M/1 Sim"], y=[s_mmm["R"][0], th_mmm, s_sep["R"][0]],
                marker_color=[EMERALD, INDIGO, CORAL], text=[f"{v:.4f}" for v in (s_mmm["R"][0], th_mmm, s_sep["R"][0])], textposition="outside",
            ))
            fig.update_yaxes(title="Mean Response Time R (s)", range=[0, s_sep["R"][0] * 1.18])
            st.plotly_chart(fig_clean(fig, f"Pooling Gain: {gain:.1f}% lower R (rho={lam/(m*mu):.2f})", h=315), use_container_width=True)

    with right:
        st.subheader("Erlang-B Staffing (M/M/m/m)")
        c1, c2, c3 = st.columns(3)
        tgt_pct = c1.slider("Target E_B (%)", 1.0, 15.0, 5.0, 0.5)
        lam_c = c2.slider("Calls/min", 1.0, 20.0, 7.0, 0.5)
        ts_c = c3.slider("Mean Ts (min)", 1.0, 10.0, 4.0, 0.5)
        m_req, eb_m, eb_prev = S.agents_needed(lam_c, ts_c, tgt_pct / 100.0)
        kpis([("Agents Needed (m)", f"{m_req}", f"E_B = {100*eb_m:.2f}% (<= {tgt_pct:.1f}%)"),
              (f"At m-1 ({m_req - 1})", f"{100*eb_prev:.2f}%", f"+{100*eb_prev - tgt_pct:.2f}% over target", "inverse")])
        ms = list(range(max(1, m_req - 6), m_req + 7))
        fig_eb = go.Figure()
        fig_eb.add_trace(go.Scatter(x=ms, y=[100 * S.erlang_b(k, lam_c * ts_c) for k in ms], mode="lines+markers", name="E_B(m)", line=dict(color=INDIGO, width=2.4), fill="tozeroy", fillcolor=EMERALD_FILL))
        fig_eb.add_trace(go.Scatter(x=[m_req], y=[100 * eb_m], mode="markers", name=f"Needed m={m_req}", marker=dict(color=EMERALD, size=12)))
        fig_eb.add_hline(y=tgt_pct, line_dash="dash", line_color=CORAL, annotation_text=f"Target {tgt_pct:.1f}%")
        fig_eb.update_xaxes(title="Agents m", dtick=1); fig_eb.update_yaxes(title="Blocking E_B (%)")
        st.plotly_chart(fig_clean(fig_eb, f"Erlang-B Curve (A = {lam_c * ts_c:.1f} Erlangs)", h=315), use_container_width=True)


def run_app():
    st.set_page_config(page_title="MC & Queueing Simulator | AIU", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Controls")
        mode = st.radio("Execution Mode", ["Fast Live Sim (On Stage)", "Exact Sheet 4 (results.json / 30 runs)"])
        seed = int(st.number_input("Seed", min_value=1, max_value=99999, value=42, step=1))
        st.markdown("**Slide Map (`Simulation.pdf`)**\n- View 1: `S5-S9` (Monte Carlo)\n- View 2: `S15` (M/M/1 Scaling)\n- View 3: `S16-S18` (Scheduling)\n- View 4: `S19` (M/M/1/K)\n- View 5: `S20-S21` (M/M/m & Erlang-B)")

    exact_mode = mode.startswith("Exact")
    R, N, warm = (30, 100_000, 5_000) if exact_mode else (5, 8_000, 400)
    res, gantt = load_json(str(S4_DIR / "results.json")), load_json(str(HERE / "code_trace.json"))["gantt"]

    st.markdown(
        "<div class='aiu-hero'><div class='aiu-title'>Monte Carlo &amp; Queueing Simulator</div>"
        "<div class='aiu-sub'>AIU Performance Evaluation &middot; Sheets 2 &amp; 4</div></div>",
        unsafe_allow_html=True,
    )
    picked = st.segmented_control("Section", VIEWS, default=VIEWS[0], key="nav_view", label_visibility="collapsed", width="stretch")
    if picked is not None:
        st.session_state.active_view = picked
    view = st.session_state.get("active_view", VIEWS[0])

    if view == VIEWS[0]: render_tab_mc(seed)
    elif view == VIEWS[1]: render_tab_q1(exact_mode, R, N, warm, seed, res)
    elif view == VIEWS[2]: render_tab_q2(exact_mode, R, N, warm, seed, res, gantt)
    elif view == VIEWS[3]: render_tab_q3(exact_mode, R, N, warm, seed, res)
    else: render_tab_q4(exact_mode, R, N, warm, seed, res)


def smoke_test():
    t0 = time.perf_counter()
    res = json.loads((S4_DIR / "results.json").read_text())
    gantt = json.loads((HERE / "code_trace.json").read_text())["gantt"]
    est, exact, _ = mc_eval("Q2: Circle Area (8x8 Box)", 10_000, 42)
    assert abs(est - exact) < 2.5
    q1 = S.replicate(lambda: S.mm1_fcfs(7, 10, N=8_000, warm=400), R=5, seed=42, t_crit=T95[5])
    assert abs(q1["Tw_delayed"][0] - 1 / 3) < 0.08
    assert abs(S.mm1k_theory(125, 0.002, 2)["P_loss"] - res["Q3"]["2"]["P_loss"][0]) < 1e-3
    m_req, eb, _ = S.agents_needed(7, 4, 0.05)
    assert m_req == 34 and eb <= 0.05 and len(gantt["jobs"]) == 7
    print(f"smoke_test OK in {time.perf_counter() - t0:.3f}s")


if st.runtime.exists():
    run_app()
elif __name__ == "__main__":
    smoke_test()
