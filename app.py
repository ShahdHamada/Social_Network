"""
Email-Eu-core  --  Link Prediction Explorer (Streamlit)
Run:  streamlit run app.py
"""
import random

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import pipeline as P

# Newer Streamlit versions replaced use_container_width=True with width="stretch"
_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}

st.set_page_config(page_title="Email-Eu-core Link Predictor", page_icon="🕸️", layout="wide")

# --------------------------------------------------------------------------
# Colour system
# --------------------------------------------------------------------------
VIOLET, TEAL, CORAL, AMBER = "#6C5CE7", "#00B8A9", "#FF6B6B", "#F59E0B"
SKY, ORANGE, GREEN, SLATE = "#38BDF8", "#FB923C", "#10B981", "#94A3B8"
INK = "#1E1B4B"

# Vivid palette that looks good on the dark network canvas
PALETTE = ["#6C5CE7", "#00B8A9", "#FF6B6B", "#FFB703", "#4F8CFF", "#F78FB3",
           "#2ECC71", "#FF9F43", "#A29BFE", "#1ABC9C", "#FD79A8"]
NET_BG, NET_TEXT = "#0F172A", "#E2E8F0"

CSS = """
<style>
/* ---------- page ---------- */
.stApp {background: radial-gradient(1200px 600px at 10% -10%, #E9E4FF 0%, transparent 60%),
                    radial-gradient(900px 500px at 100% 0%, #D9F7F3 0%, transparent 55%),
                    #F6F5FF;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {color: #1E1B4B; letter-spacing: -0.01em;}
header[data-testid="stHeader"] {background: transparent;}

/* ---------- hero ---------- */
.hero {background: linear-gradient(120deg, #6C5CE7, #8E7CF3, #00B8A9, #6C5CE7);
       background-size: 300% 300%; animation: flow 14s ease infinite;
       border-radius: 22px; padding: 30px 34px; color: #fff; margin-bottom: 22px;
       box-shadow: 0 14px 40px rgba(108, 92, 231, .35); position: relative; overflow: hidden;}
.hero:after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
             border-radius: 50%; background: rgba(255,255,255,.12);}
.hero h1 {color: #fff !important; margin: 0 0 6px 0; font-size: 2.1rem; font-weight: 800;}
.hero p {margin: 0 0 14px 0; font-size: 1.05rem; opacity: .95; max-width: 780px;}
.pill {display: inline-block; background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.35);
       backdrop-filter: blur(6px); padding: 5px 14px; border-radius: 999px; margin: 0 8px 6px 0;
       font-size: .88rem; font-weight: 600;}
@keyframes flow {0%{background-position: 0% 50%} 50%{background-position: 100% 50%} 100%{background-position: 0% 50%}}
@keyframes rise {from{opacity: 0; transform: translateY(14px)} to{opacity: 1; transform: none}}
@keyframes grow {from{width: 0}}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 8px; background: #fff; padding: 6px; border-radius: 16px;
                                  box-shadow: 0 4px 18px rgba(108,92,231,.12);}
.stTabs [data-baseweb="tab"] {height: 46px; border-radius: 12px; padding: 0 20px; font-weight: 700;
                              transition: all .2s ease;}
.stTabs [data-baseweb="tab"]:hover {background: #F0EEFF;}
.stTabs [aria-selected="true"] {background: linear-gradient(90deg, #6C5CE7, #8E7CF3) !important;
                                box-shadow: 0 6px 16px rgba(108,92,231,.35);}
.stTabs [aria-selected="true"] p {color: #fff !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---------- buttons ---------- */
.stButton > button {border: 0; border-radius: 12px; font-weight: 700; padding: .55rem 1rem;
                    background: linear-gradient(90deg, #6C5CE7, #00B8A9); box-shadow: 0 6px 16px rgba(0,184,169,.25);
                    transition: transform .15s ease, box-shadow .15s ease;}
.stButton > button p {color: #fff !important;}
.stButton > button:hover {transform: translateY(-2px) scale(1.01); box-shadow: 0 10px 22px rgba(108,92,231,.35);}
.stButton > button:active {transform: translateY(0) scale(.99);}

/* ---------- metric cards ---------- */
div[data-testid="stMetric"] {background: #fff; border-radius: 16px; padding: 14px 18px;
                             border-left: 6px solid #6C5CE7; box-shadow: 0 4px 16px rgba(30,27,75,.08);
                             transition: transform .2s ease, box-shadow .2s ease; animation: rise .5s ease both;}
div[data-testid="stMetric"]:hover {transform: translateY(-3px); box-shadow: 0 12px 26px rgba(108,92,231,.2);}
div[data-testid="stMetricLabel"] p {font-weight: 600; color: #5B5B8F;}
div[data-testid="stMetricValue"] {color: #1E1B4B; font-weight: 800;}

/* ---------- custom cards ---------- */
.card {background: #fff; border-radius: 18px; padding: 18px 20px; box-shadow: 0 6px 22px rgba(30,27,75,.09);
       animation: rise .55s ease both; transition: transform .2s ease, box-shadow .2s ease; height: 100%;}
.card:hover {transform: translateY(-3px); box-shadow: 0 14px 30px rgba(108,92,231,.22);}
.card-label {font-size: .82rem; text-transform: uppercase; letter-spacing: .06em; color: #6B6B99; font-weight: 700;}
.card-value {font-size: 2.5rem; font-weight: 800; line-height: 1.15; margin: 4px 0 10px 0;}
.card-text {font-size: 1.35rem; font-weight: 800; margin: 6px 0 10px 0;}
.bar {position: relative; height: 12px; background: #ECEBFF; border-radius: 999px; margin-bottom: 12px; overflow: visible;}
.bar-fill {height: 100%; border-radius: 999px; animation: grow .9s ease both;}
.bar-mark {position: absolute; left: 50%; top: -4px; width: 2px; height: 20px; background: #1E1B4B55;}
.chip {display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .82rem; font-weight: 700;}

.verdict {border-radius: 14px; padding: 14px 18px; font-weight: 600; margin: 14px 0 6px 0; animation: rise .5s ease both;}
.verdict.ok {background: #E6FBF3; color: #086A4A; border: 1px solid #A7F0D2;}
.verdict.bad {background: #FFECEC; color: #9B1C1C; border: 1px solid #FFC2C2;}
.verdict.info {background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE;}

.section {display: flex; align-items: center; gap: 12px; margin: 26px 0 10px 0;}
.section .dot {width: 8px; height: 30px; border-radius: 6px; background: linear-gradient(#6C5CE7, #00B8A9);}
.section .t {font-size: 1.3rem; font-weight: 800; color: #1E1B4B;}
.section .s {font-size: .9rem; color: #6B6B99;}

.podium {text-align: center;}
.podium .medal {font-size: 2rem;}
.podium .who {font-size: 1.5rem; font-weight: 800; color: #1E1B4B;}
.podium .pr {font-size: 1.9rem; font-weight: 800;}

/* ---------- charts / tables / networks ---------- */
div[data-testid="stVegaLiteChart"], div[data-testid="stArrowVegaLiteChart"] {background: #fff; border-radius: 18px;
    padding: 12px; box-shadow: 0 6px 22px rgba(30,27,75,.08);}
div[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden; box-shadow: 0 6px 22px rgba(30,27,75,.08);}
iframe {border-radius: 18px;}
div[data-testid="stNumberInput"] input {border-radius: 10px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #ECE8FF 0%, #E0F7F4 100%);
                                  border-right: 1px solid #DAD6FF;}
.side-title {font-size: 1.5rem; font-weight: 800; color: #1E1B4B; margin-bottom: 2px;}
.side-sub {color: #6B6B99; font-size: .85rem; margin-bottom: 14px;}
.side-card {background: rgba(255,255,255,.75); border-radius: 14px; padding: 12px 14px; margin-bottom: 10px;
            box-shadow: 0 3px 12px rgba(30,27,75,.07);}
.side-card .k {font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: #6B6B99; font-weight: 700;}
.side-card .v {font-size: 1.05rem; font-weight: 700; color: #1E1B4B;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Load (or build once) the cached artifacts
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    return P.load_artifacts()


def ensure_artifacts():
    if not P.CACHE_FILE.exists():
        with st.status("First run: building features and training the models "
                       "(about 1-3 minutes, only once)...", expanded=True) as status:
            bar = st.progress(0.0)

            def progress(frac, msg):
                bar.progress(frac)
                st.write(msg)

            P.build_artifacts(progress)
            status.update(label="Model is ready", state="complete", expanded=False)
    try:
        return load_artifacts()
    except Exception:                       # e.g. cache made with another library version
        P.CACHE_FILE.unlink(missing_ok=True)
        load_artifacts.clear()
        st.warning("The cache could not be read, rebuilding it. Please wait...")
        st.rerun()


A = ensure_artifacts()
G_u, G_train, dept = A["G_u"], A["G_train"], A["dept"]
S = A["summary"]
NODE = A["node_table"].set_index("node")
N = S["nodes"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def community_color(cid):
    return PALETTE[cid % len(PALETTE)] if cid < 11 else SLATE


def show_network(nodes, edges, height=520):
    """nodes: list of dict(id,label,color,size,title) | edges: list of (a,b,dict)."""
    from pyvis.network import Network
    net = Network(height=f"{height}px", width="100%", bgcolor=NET_BG,
                  font_color=NET_TEXT, cdn_resources="in_line", notebook=False)
    for n in nodes:
        net.add_node(n["id"], label=str(n["label"]), color=n["color"],
                     size=n.get("size", 14), title=n.get("title", ""))
    for a, b, kw in edges:
        net.add_edge(a, b, **kw)
    net.set_options("""{
      "nodes": {"borderWidth": 2, "borderWidthSelected": 4,
                "shadow": {"enabled": true, "size": 14, "x": 0, "y": 0, "color": "rgba(255,255,255,0.25)"},
                "font": {"color": "#E2E8F0", "size": 14}},
      "edges": {"smooth": {"type": "continuous"}, "selectionWidth": 2},
      "physics": {"barnesHut": {"gravitationalConstant": -6000, "springLength": 110},
                  "stabilization": {"iterations": 150}},
      "interaction": {"hover": true, "tooltipDelay": 80, "hideEdgesOnDrag": false}
    }""")
    components.html(net.generate_html(), height=height + 15)


def node_title(n):
    r = NODE.loc[n]
    return (f"Person {n}\nDepartment {int(r.department)}\nDegree {int(r.degree)}\n"
            f"Community {int(r.community)}")


def fmt_pct(x):
    return f"{x:.1%}"


def section(title, sub=""):
    s = f'<div class="s">{sub}</div>' if sub else ""
    st.markdown(f'<div class="section"><div class="dot"></div><div><div class="t">{title}</div>{s}</div></div>',
                unsafe_allow_html=True)


def prob_card(label, p, accent, tag):
    return (f'<div class="card" style="border-top:6px solid {accent}">'
            f'<div class="card-label">{label}</div>'
            f'<div class="card-value" style="color:{accent}">{p:.1%}</div>'
            f'<div class="bar"><div class="bar-fill" style="width:{p * 100:.1f}%;background:{accent}"></div>'
            f'<div class="bar-mark"></div></div>'
            f'<span class="chip" style="background:{accent}22;color:{accent}">{tag}</span></div>')


def text_card(label, text, accent, tag):
    return (f'<div class="card" style="border-top:6px solid {accent}">'
            f'<div class="card-label">{label}</div>'
            f'<div class="card-text" style="color:{accent}">{text}</div>'
            f'<span class="chip" style="background:{accent}22;color:{accent}">{tag}</span></div>')


def show_chart(chart, height=300):
    chart = (chart.properties(height=height)
             .configure_view(strokeWidth=0)
             .configure_axis(labelColor="#4B4B7A", titleColor="#1E1B4B", gridColor="#ECEBFF",
                             domainColor="#C9C6F2", labelFontSize=12, titleFontSize=13)
             .configure_legend(labelColor="#1E1B4B", titleColor="#1E1B4B", labelFontSize=12)
             .configure_title(color="#1E1B4B", fontSize=15, anchor="start"))
    st.altair_chart(chart, **STRETCH, theme=None)


def gradient(c1, c2):
    return alt.Gradient(gradient="linear", stops=[alt.GradientStop(color=c1, offset=0),
                                                  alt.GradientStop(color=c2, offset=1)],
                        x1=1, x2=1, y1=1, y2=0)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">🕸️ Link Predictor</div>'
                '<div class="side-sub">Introduction to Social Networks - final project</div>',
                unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-card"><div class="k">Dataset</div><div class="v">email-Eu-core (SNAP)</div></div>'
        f'<div class="side-card"><div class="k">People</div><div class="v">👥 {S["nodes"]:,}</div></div>'
        f'<div class="side-card"><div class="k">Email links (undirected)</div><div class="v">✉️ {S["edges_undirected"]:,}</div></div>'
        f'<div class="side-card"><div class="k">Departments</div><div class="v">🏢 {S["departments"]}</div></div>'
        f'<div class="side-card"><div class="k">Model</div><div class="v">🤖 {A["best_model_name"]}</div></div>'
        f'<div class="side-card"><div class="k">Training graph</div><div class="v">{S["train_edges"]:,} edges (80 %)</div></div>'
        f'<div class="side-card"><div class="k">Held-out test edges</div><div class="v">{S["test_edges"]:,} (20 %)</div></div>',
        unsafe_allow_html=True)
    st.info("The model only sees the training graph. The full dataset is used only to "
            "show whether a predicted link really exists.", icon="🔒")
    if st.button("🔄 Rebuild model from scratch", **STRETCH):
        P.CACHE_FILE.unlink(missing_ok=True)
        load_artifacts.clear()
        st.rerun()

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown(
    f'<div class="hero"><h1>Who emails whom? 🕸️</h1>'
    f'<p>Pick two people and the model estimates the probability that they exchange emails, '
    f'using department information <b>and</b> social-network features.</p>'
    f'<span class="pill">👥 {S["nodes"]:,} people</span>'
    f'<span class="pill">✉️ {S["edges_undirected"]:,} links</span>'
    f'<span class="pill">🏢 {S["departments"]} departments</span>'
    f'<span class="pill">🤖 {A["best_model_name"]}</span></div>',
    unsafe_allow_html=True)

tab_pred, tab_rec, tab_data, tab_model = st.tabs(
    ["🔗 Predict a link", "⭐ Recommend contacts", "📊 Dataset explorer", "🧪 Model results"])

# ==========================================================================
# TAB 1  -  Predict a link
# ==========================================================================
with tab_pred:
    st.session_state.setdefault("u", 160)
    st.session_state.setdefault("v", 121)

    def pick_real():
        u, v = random.choice(A["test_edges"])
        st.session_state.u, st.session_state.v = int(u), int(v)
        st.toast("Loaded a real held-out link", icon="✅")

    def pick_fake():
        u, v = random.choice(A["negative_test"])
        st.session_state.u, st.session_state.v = int(u), int(v)
        st.toast("Loaded a pair with no link", icon="🚫")

    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1.3], vertical_alignment="bottom")
    u = c1.number_input("Person u", 0, N - 1, key="u", step=1)
    v = c2.number_input("Person v", 0, N - 1, key="v", step=1)
    c3.button("🎲 Random real link (held-out)", on_click=pick_real, **STRETCH)
    c4.button("🎲 Random non-link", on_click=pick_fake, **STRETCH)

    if u == v:
        st.warning("Choose two different people.")
    else:
        row, p_before, p_after = P.predict_pair(A, u, v)
        truth = G_u.has_edge(u, v)
        in_train = G_train.has_edge(u, v)

        m1, m2, m3 = st.columns(3)
        m1.markdown(prob_card("After SNA (all 16 features)", p_after, VIOLET,
                              "🔗 Link predicted" if p_after >= 0.5 else "⛔ No link predicted"),
                    unsafe_allow_html=True)
        m2.markdown(prob_card("Before SNA (department only)", p_before, AMBER,
                              "🔗 Link predicted" if p_before >= 0.5 else "⛔ No link predicted"),
                    unsafe_allow_html=True)
        if truth and not in_train:
            m3.markdown(text_card("Ground truth", "Connected", GREEN, "held-out test link"),
                        unsafe_allow_html=True)
        elif truth:
            m3.markdown(text_card("Ground truth", "Connected", GREEN, "was in the training graph"),
                        unsafe_allow_html=True)
        else:
            m3.markdown(text_card("Ground truth", "Not connected", SLATE, "no email link"),
                        unsafe_allow_html=True)

        verdict_ok = (p_after >= 0.5) == truth
        if in_train:
            st.markdown('<div class="verdict info">ℹ️ This link belongs to the training graph. It is hidden from '
                        'the features below, the same way it was hidden when the model was trained.</div>',
                        unsafe_allow_html=True)
        elif verdict_ok:
            st.markdown("<div class='verdict ok'>✅ The model's prediction matches the real data.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='verdict bad'>❌ The model's prediction does not match the real data "
                        "for this pair.</div>", unsafe_allow_html=True)

        left, right = st.columns([1.05, 1])
        with left:
            section("Why? The features of this pair", "Compared with the typical linked and non-linked pair")
            med = A["class_medians"]
            tbl = pd.DataFrame({
                "This pair": row,
                "Typical linked pair": med["Linked (median)"],
                "Typical non-linked pair": med["Not linked (median)"],
            })
            tbl.insert(0, "Meaning", [P.FEATURE_MEANING[f] for f in tbl.index])
            styled = (tbl.style.format({c: "{:.4g}" for c in tbl.columns[1:]})
                      .set_properties(subset=["This pair"], **{"font-weight": "700", "color": VIOLET}))
            st.dataframe(styled, **STRETCH, height=600)
        with right:
            section("Shared contacts", "Who both people already email")
            Gv = G_train
            common = sorted(set(Gv.neighbors(u)) & set(Gv.neighbors(v)))
            st.write(f"**{len(common)}** shared contacts "
                     f"(person {u}: {Gv.degree(u)} contacts, person {v}: {Gv.degree(v)} contacts).")
            shown = sorted(common, key=lambda n: -Gv.degree(n))[:40]
            nodes = [{"id": u, "label": u, "color": SKY, "size": 26, "title": node_title(u)},
                     {"id": v, "label": v, "color": ORANGE, "size": 26, "title": node_title(v)}]
            nodes += [{"id": n, "label": n, "color": "#A78BFA", "size": 12, "title": node_title(n)}
                      for n in shown]
            edges = []
            for n in shown:
                edges.append((u, n, {"color": "#475569"}))
                edges.append((v, n, {"color": "#475569"}))
            edges.append((u, v, {"color": CORAL if p_after >= 0.5 else "#94A3B8",
                                 "dashes": True, "width": 3,
                                 "title": f"Predicted probability {p_after:.1%}"}))
            show_network(nodes, edges, height=470)
            st.caption("🔵 u  ·  🟠 v  ·  🟣 shared contacts (top 40 by degree)  ·  "
                       "dashed line = the predicted link.")

# ==========================================================================
# TAB 2  -  Recommend contacts
# ==========================================================================
with tab_rec:
    section("Who is this person most likely to email next?",
            "Top candidates the person has no link to in the training graph")
    c1, c2 = st.columns([1, 1])
    person = c1.number_input("Person", 0, N - 1, value=160, step=1, key="rec_person")
    k = c2.slider("How many recommendations", 5, 20, 10)

    rec = P.recommend(A, int(person), k)
    hits = int(rec["real_link_in_dataset"].sum())
    a, b, c = st.columns(3)
    a.metric("Department", int(NODE.loc[person, "department"]))
    b.metric("Existing contacts (training graph)", G_train.degree(person))
    c.metric(f"Real links among the top {k}", f"{hits} / {k}",
             help="Pairs the model never saw, which actually exist in the full dataset.")

    # podium for the top 3
    medals = ["🥇", "🥈", "🥉"]
    accents = [AMBER, SLATE, "#C2813D"]
    pcols = st.columns(3)
    st.write("")
    for i, col in enumerate(pcols):
        if i >= len(rec):
            break
        r = rec.iloc[i]
        real = "✅ real link" if r.real_link_in_dataset else "no link in dataset"
        col.markdown(
            f'<div class="card podium" style="border-top:6px solid {accents[i]}">'
            f'<div class="medal">{medals[i]}</div>'
            f'<div class="who">Person {int(r.person)}</div>'
            f'<div class="pr" style="color:{VIOLET}">{r.probability:.1%}</div>'
            f'<span class="chip" style="background:{GREEN if r.real_link_in_dataset else SLATE}22;'
            f'color:{GREEN if r.real_link_in_dataset else "#64748B"}">{real}</span></div>',
            unsafe_allow_html=True)

    left, right = st.columns([1.1, 1])
    with left:
        show_df = rec.copy()
        show_df["probability"] = show_df["probability"] * 100
        show_df["same_department"] = show_df["same_department"].map({True: "✅", False: "—"})
        show_df["same_community"] = show_df["same_community"].map({True: "✅", False: "—"})
        show_df["real_link_in_dataset"] = show_df["real_link_in_dataset"].map({True: "✅ Yes", False: "No"})
        show_df.columns = ["Person", "Department", "Probability", "Shared contacts",
                           "Same department", "Same community", "Real link in dataset"]
        st.dataframe(
            show_df, **STRETCH, hide_index=True,
            column_config={"Probability": st.column_config.ProgressColumn(
                "Probability", format="%.1f%%", min_value=0, max_value=100)})
        st.caption("Candidates are people the selected person has no link to in the training graph. "
                   "'Real link in dataset' reveals links that were hidden from the model.")
    with right:
        nodes = [{"id": int(person), "label": int(person), "color": SKY, "size": 28,
                  "title": node_title(person)}]
        edges = []
        for _, r in rec.iterrows():
            n = int(r.person)
            nodes.append({"id": n, "label": n, "size": 12 + 14 * r.probability,
                          "color": "#34D399" if r.real_link_in_dataset else ORANGE,
                          "title": f"{node_title(n)}\nP(link) = {r.probability:.1%}"})
            edges.append((int(person), n, {"dashes": True, "width": 1 + 4 * r.probability,
                                           "color": "#64748B"}))
        show_network(nodes, edges, height=470)
        st.caption("🔵 selected person  ·  🟢 recommended and really linked in the dataset  ·  "
                   "🟠 recommended but no link in the dataset  ·  thicker line = higher probability.")

# ==========================================================================
# TAB 3  -  Dataset explorer
# ==========================================================================
with tab_data:
    section("Dataset summary", "The email-Eu-core network at a glance")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("People (nodes)", f"{S['nodes']:,}")
    k2.metric("Undirected edges", f"{S['edges_undirected']:,}")
    k3.metric("Directed edges", f"{S['edges_directed']:,}")
    k4.metric("Self-loops removed", S["self_loops"])
    k5.metric("Isolated people", S["isolated"])
    st.write("")
    k6, k7, k8, k9, k10 = st.columns(5)
    k6.metric("Average degree", f"{S['avg_degree']:.2f}")
    k7.metric("Max degree", S["max_degree"])
    k8.metric("Density", f"{S['density']:.3f}")
    k9.metric("Communities (Louvain)", f"{S['communities_multi']} + {S['communities_total'] - S['communities_multi']} isolated")
    k10.metric("Modularity", f"{S['modularity']:.4f}")

    d1, d2 = st.columns(2)
    with d1:
        section("People per department")
        ds = A["dept_sizes"]
        if isinstance(ds, pd.DataFrame):
            ds = ds.iloc[:, 0]
        ddf = pd.DataFrame({"Department": [str(i) for i in ds.index], "People": ds.values})
        order = list(ddf["Department"])
        ch = alt.Chart(ddf).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Department:N", sort=order, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("People:Q"),
            color=alt.Color("People:Q", scale=alt.Scale(range=[TEAL, VIOLET]), legend=None),
            tooltip=["Department", "People"])
        show_chart(ch, 280)
    with d2:
        section("Degree distribution")
        counts, edges_ = np.histogram(A["degree_values"], bins=30)
        hdf = pd.DataFrame({"Degree": [int(e) for e in edges_[:-1]], "People": counts})
        ch = alt.Chart(hdf).mark_area(
            line={"color": VIOLET, "strokeWidth": 3}, interpolate="monotone",
            color=gradient("#FFFFFF00", "#6C5CE7AA"), point=alt.OverlayMarkDef(color=VIOLET, size=40)
        ).encode(x=alt.X("Degree:Q"), y=alt.Y("People:Q"), tooltip=["Degree", "People"])
        show_chart(ch, 280)

    section("Top 10 people by degree", "The most connected people in the network")
    top = A["node_table"].sort_values("degree", ascending=False).head(10)
    st.dataframe(top.round(4), **STRETCH, hide_index=True,
                 column_config={"degree": st.column_config.ProgressColumn(
                     "degree", min_value=0, max_value=int(top["degree"].max()), format="%d")})

    st.divider()
    section("Look up a person", "Their profile and their most-connected contacts")
    e1, e2 = st.columns([1, 3])
    who = e1.number_input("Person", 0, N - 1, value=5, step=1, key="explore_person")
    r = NODE.loc[who]
    e1.markdown(
        f'<div class="card"><div class="card-label">Profile</div>'
        f'<div style="line-height:1.9;margin-top:6px">'
        f'🏢 <b>Department:</b> {int(r.department)}<br>🧩 <b>Community:</b> {int(r.community)}<br>'
        f'🔗 <b>Degree:</b> {int(r.degree)}<br>⭐ <b>PageRank:</b> {r.pagerank:.5f}<br>'
        f'🌉 <b>Betweenness:</b> {r.betweenness:.5f}<br>🎯 <b>Closeness:</b> {r.closeness:.4f}<br>'
        f'🕸️ <b>Clustering:</b> {r.clustering:.3f}</div></div>',
        unsafe_allow_html=True)
    with e2:
        nbrs = sorted(G_u.neighbors(who), key=lambda n: -G_u.degree(n))[:50]
        nodes = [{"id": int(who), "label": int(who), "size": 28, "color": CORAL,
                  "title": node_title(who)}]
        nodes += [{"id": int(n), "label": int(n), "size": 10 + min(G_u.degree(n), 120) / 8,
                   "color": community_color(int(NODE.loc[n, "community"])),
                   "title": node_title(n)} for n in nbrs]
        ego = G_u.subgraph(set(nbrs) | {who})
        edges = [(int(a), int(b), {"color": "#334155"}) for a, b in ego.edges()]
        show_network(nodes, edges, height=470)
        st.caption(f"Person {who} (red) and up to 50 of their most-connected contacts "
                   "(colour = community found on the full graph).")

# ==========================================================================
# TAB 4  -  Model results
# ==========================================================================
with tab_model:
    section("1. Model choice", "Validation set, test set untouched")
    st.dataframe(A["validation"].set_index("Model").style.format("{:.4f}").highlight_max(axis=0, color="#C9F5E8"),
                 **STRETCH)
    st.caption(f"{A['best_model_name']} was selected by validation F1-score and used for "
               "both feature sets.")

    section("2. Before vs After SNA", "Same model, same split, test edges removed first")
    res = A["results"]
    st.dataframe(res.style.format({"Before SNA": "{:.2%}", "After SNA": "{:.2%}",
                                   "Difference (pp)": "{:+.2f}"})
                 .background_gradient(cmap="Purples", subset=["Before SNA", "After SNA"], vmin=0, vmax=1.2),
                 **STRETCH)

    g1, g2 = st.columns(2)
    with g1:
        long = (res[["Before SNA", "After SNA"]].reset_index()
                .rename(columns={res.index.name or "index": "Metric"})
                .melt("Metric", var_name="Feature set", value_name="Score"))
        ch = alt.Chart(long, title="Metrics").mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Metric:N", axis=alt.Axis(labelAngle=-20), title=None),
            xOffset="Feature set:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Feature set:N", scale=alt.Scale(domain=["Before SNA", "After SNA"],
                                                           range=[AMBER, VIOLET])),
            tooltip=["Metric", "Feature set", alt.Tooltip("Score:Q", format=".2%")])
        show_chart(ch, 340)
    with g2:
        frames, labels = [], []
        for key, (fpr, tpr) in A["roc"].items():
            lab = f"{key} (AUC = {res.loc['ROC-AUC', key]:.3f})"
            labels.append(lab)
            frames.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Model": lab}))
        rdf = pd.concat(frames)
        ch = alt.Chart(rdf, title="ROC curves (test set)").mark_line(strokeWidth=3.5, interpolate="monotone").encode(
            x=alt.X("FPR:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("TPR:Q", title="True positive rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", scale=alt.Scale(domain=labels, range=[AMBER, VIOLET][:len(labels)]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            strokeDash=[6, 5], color=SLATE).encode(x="x:Q", y="y:Q")
        show_chart(ch + diag, 340)

    section("3. Confusion matrices", "Test set")
    cc1, cc2 = st.columns(2)
    for col, key, hi in zip((cc1, cc2), ("Before SNA", "After SNA"), (AMBER, VIOLET)):
        with col:
            cm = np.asarray(A["confusion"][key])
            names = ["No link", "Link"]
            cdf = pd.DataFrame([{"Actual": names[i], "Predicted": names[j], "Count": int(cm[i, j]),
                                 "light": bool(cm[i, j] > cm.max() / 2)}
                                for i in range(2) for j in range(2)])
            base = alt.Chart(cdf, title=key).encode(
                x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Actual:N", sort=names))
            heat = base.mark_rect(cornerRadius=8, stroke="#fff", strokeWidth=3).encode(
                color=alt.Color("Count:Q", scale=alt.Scale(range=["#F3F1FF", hi]), legend=None),
                tooltip=["Actual", "Predicted", "Count"])
            txt = base.mark_text(fontSize=22, fontWeight="bold").encode(
                text="Count:Q",
                color=alt.condition("datum.light", alt.value("white"), alt.value(INK)))
            show_chart(heat + txt, 300)

    section("4. Which network features matter?", "Permutation importance, F1 drop")
    h1, h2 = st.columns(2)

    def importance_chart(df, label_col, val_col, std_col, title, color_pair):
        d = df.copy()
        d["label"] = d[label_col].astype(str).map(lambda s: s.split(" (")[0])
        d["lo"] = d[val_col] - d[std_col]
        d["hi"] = d[val_col] + d[std_col]
        order = list(d.sort_values(val_col, ascending=False)["label"])
        base = alt.Chart(d, title=title).encode(
            y=alt.Y("label:N", sort=order, title=None))
        bars = base.mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
            x=alt.X(f"{val_col}:Q", title="Mean F1 decrease when shuffled"),
            color=alt.Color(f"{val_col}:Q", scale=alt.Scale(range=list(color_pair)), legend=None),
            tooltip=["label", alt.Tooltip(f"{val_col}:Q", format=".4f"), alt.Tooltip(f"{std_col}:Q", format=".4f")])
        err = base.mark_rule(color=INK, strokeWidth=2).encode(x="lo:Q", x2="hi:Q")
        return bars + err

    with h1:
        fi = A["feature_importance"].head(10)
        show_chart(importance_chart(fi, "Feature", "Mean F1 decrease", "Std",
                                    "Top 10 single features", (TEAL, VIOLET)), 360)
    with h2:
        gi = A["group_importance"]
        show_chart(importance_chart(gi, "Relationship type", "Mean F1 drop", "Std",
                                    "Feature groups (type of relationship)", (AMBER, CORAL)), 360)

    top_group = A["group_importance"].iloc[0]["Relationship type"].split(" (")[0]
    top_feat = A["feature_importance"].iloc[0]["Feature"]
    st.info(f"**Insight:** the strongest signal is **{top_group.lower()}** "
            f"(best single feature: `{top_feat}`). People mostly email people who share contacts "
            "with them, and department alone explains only a small part of who communicates. "
            "Importance is predictive evidence, not proof of cause.", icon="💡")
