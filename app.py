# Mobile Phone Addiction Prediction - dashboard (form-based UI).  Run: streamlit run app.py
from pathlib import Path
import joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt, seaborn as sns
import plotly.graph_objects as go

# initial_sidebar_state="collapsed": we no longer use a sidebar at all
st.set_page_config(page_title="Mobile Phone Addiction Prediction", page_icon="📱",
                   layout="wide", initial_sidebar_state="collapsed")
HERE = Path(__file__).parent

@st.cache_resource
def load():
    files = ["phone_addiction_model", "scaler", "encoder", "columns", "results"]
    return [joblib.load(HERE / f"{f}.pkl") for f in files] + [pd.read_csv(HERE / "data_used.csv")]

try:
    model, scaler, encoder, columns, res, df = load()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

# ---------- CSS ----------
# All styling lives in this one block (no blank lines inside, so Streamlit renders it correctly)
st.markdown("""
<style>
#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.stApp {background: #F8FAFC; color: #0F172A;}
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3, h4 {color: #0F172A;}
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] li {color: #0F172A;}
.hero {background: linear-gradient(120deg, #0F766E 0%, #14B8A6 60%, #F97316 130%); border-radius: 24px; padding: 2rem 2rem 1.6rem 2rem; box-shadow: 0 10px 30px rgba(15,118,110,0.25); margin-bottom: 1rem;}
.hero h1 {color: #FFFFFF !important; margin: 0; font-size: 2.2rem; font-weight: 800;}
.hero p {color: #E6FFFA !important; margin: .4rem 0 0 0; font-size: 1.05rem;}
.info-banner {background: #FFF7ED; border: 1px solid #FED7AA; color: #9A3412; padding: .8rem 1.1rem; border-radius: 14px; font-weight: 600; margin-bottom: 1rem;}
.steps {display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-bottom: 1.2rem;}
.step {padding: .45rem 1rem; border-radius: 999px; font-weight: 600; font-size: .95rem; background: #E2E8F0; color: #64748B;}
.step.active {background: #0F766E; color: #FFFFFF; box-shadow: 0 4px 12px rgba(15,118,110,0.35);}
.step.done {background: #CCFBF1; color: #0F766E;}
.arrow {color: #94A3B8; font-weight: 700;}
[data-testid="stForm"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 22px; padding: 1.4rem 1.6rem; box-shadow: 0 8px 24px rgba(15,23,42,0.06);}
.sec-title {font-size: 1.15rem; font-weight: 700; color: #0F766E; border-bottom: 2px solid #CCFBF1; padding-bottom: .3rem; margin: .6rem 0 .8rem 0;}
.stButton button {border-radius: 999px; border: 2px solid #F97316; color: #C2410C; background: #FFFFFF; font-weight: 700; padding: .6rem 1.4rem;}
.stButton button:hover {background: #FFF7ED; border-color: #EA580C; color: #9A3412;}
[data-testid="stFormSubmitButton"] button {width: 100%; background: linear-gradient(90deg, #0F766E, #14B8A6); border: none; border-radius: 999px; padding: .85rem 1rem; box-shadow: 0 6px 16px rgba(15,118,110,0.35);}
[data-testid="stFormSubmitButton"] button p {color: #FFFFFF !important; font-size: 1.1rem; font-weight: 700;}
[data-testid="stFormSubmitButton"] button:hover {transform: translateY(-2px); filter: brightness(1.05);}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 4px 14px rgba(15,23,42,0.05);}
.result-card {display: flex; align-items: center; gap: 1.2rem; border-radius: 22px; padding: 1.4rem 1.8rem; margin: 1.2rem 0 1rem 0; box-shadow: 0 8px 24px rgba(15,23,42,0.08);}
.result-emoji {font-size: 3.2rem;}
.result-title {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.result-sub {font-size: 1.05rem; font-weight: 500; opacity: .9;}
.mcard {background: #FFFFFF; border-radius: 18px; padding: 1.1rem 1.3rem; border: 1px solid #E2E8F0; box-shadow: 0 4px 14px rgba(15,23,42,0.06); text-align: center; margin-bottom: .6rem;}
.mlabel {color: #64748B; font-size: .9rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
.mvalue {font-size: 2rem; font-weight: 800;}
.pbar {background: #E2E8F0; border-radius: 999px; height: 18px; overflow: hidden; margin: .3rem 0 1rem 0;}
.pbar div {height: 100%; border-radius: 999px;}
.tip {background: #FFFFFF; border-left: 6px solid #0F766E; border-radius: 14px; padding: .9rem 1.2rem; margin-bottom: .7rem; box-shadow: 0 3px 10px rgba(15,23,42,0.05); color: #0F172A;}
.tip.warn {border-left-color: #F97316;}
.pills {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem;}
.pill {background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35); color: #FFFFFF; padding: .3rem .85rem; border-radius: 999px; font-size: .88rem; font-weight: 600;}
[data-testid="stVerticalBlockBorderWrapper"], .st-key-card_you, .st-key-card_screen, .st-key-card_life {border-radius: 20px;}
.st-key-card_you, .st-key-card_screen, .st-key-card_life {background: #FFFFFF; border: 1px solid #E2E8F0; padding: 1.1rem 1.4rem 1rem 1.4rem; box-shadow: 0 8px 24px rgba(15,23,42,0.06);}
.st-key-card_screen {border-top: 5px solid #14B8A6;}
.st-key-card_you {border-top: 5px solid #F97316;}
.st-key-card_life {border-top: 5px solid #6366F1;}
.chip {display: inline-block; padding: .4rem 1rem; border-radius: 999px; font-weight: 700; font-size: .95rem; margin: .2rem 0 .8rem 0;}
.live-title {font-size: 1.15rem; font-weight: 700; color: #0F172A; margin: 1.2rem 0 .2rem 0;}
.split {display: flex; height: 22px; border-radius: 999px; overflow: hidden; background: #E2E8F0; margin: .5rem 0 .4rem 0;}
.split div {height: 100%;}
.legend {display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .88rem; color: #475569; margin-bottom: 1rem;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: .35rem;}
.stButton button {width: 100%;}
button[kind="primary"], [data-testid="stBaseButton-primary"] {background: linear-gradient(90deg, #0F766E, #14B8A6) !important; border: none !important; border-radius: 999px; padding: .85rem 1rem; box-shadow: 0 6px 16px rgba(15,118,110,0.35);}
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p {color: #FFFFFF !important; font-size: 1.1rem; font-weight: 700;}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {transform: translateY(-2px); filter: brightness(1.05);}
button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled {background: #CBD5E1 !important; box-shadow: none; transform: none;}
.stTabs [data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}
.stTabs [aria-selected="true"] {color: #0F766E;}
@media (max-width: 640px) {
.hero {padding: 1.2rem;}
.hero h1 {font-size: 1.5rem;}
.result-card {flex-direction: column; text-align: center;}
.result-title {font-size: 1.5rem;}
[data-testid="stForm"] {padding: 1rem;}
}
</style>
""", unsafe_allow_html=True)

# ---------- Header, banner ----------
st.markdown(f"""
<div class="hero"><h1>📱 Mobile Phone Addiction Prediction</h1>
<p>Understand your screen habits with machine learning: quick, private and easy to use.</p>
<div class="pills"><span class="pill">🧠 Model: {res['best']}</span><span class="pill">📊 {len(df):,} student records</span><span class="pill">🔒 Nothing is stored</span></div></div>
<div class="info-banner">⏱️ Answer the three sections below to check your addiction risk in 10 seconds</div>
""", unsafe_allow_html=True)
steps_slot = st.empty()   # filled later, after we know whether a result exists

if res["source"].startswith("SYNTHETIC"):
    st.warning("Demo mode: trained on synthetic data. Results are not real research findings.")

# ---------- Helpers ----------
LABELS = {"Age": "Age", "Gender": "Gender", "Daily_Screen_Time": "Daily screen time",
          "Social_Media_Hours": "Social media hours", "Gaming_Hours": "Gaming hours",
          "Sleep_Hours": "Sleep hours", "Study_Hours": "Study hours",
          "Phone_Pickups": "Phone unlocks per day", "Anxiety_Level": "Anxiety level",
          "Academic_Performance": "Academic score"}
GENDER_ICON = {"Male": "👦", "Female": "👧"}

# Default value of every form widget (used by the Reset button)
DEFAULTS = {"f_age": 21, "f_gender": list(encoder.classes_)[0], "f_screen": 6.0, "f_social": 2.5,
            "f_gaming": 1.0, "f_pickups": 90, "f_sleep": 7.0, "f_study": 3.0,
            "f_anxiety": 4, "f_academic": 70}

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

def reset_form():
    """Clear the result and put every form field back to its default."""
    st.session_state.pop("result", None)
    st.session_state.pop("celebrate", None)
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

# PREDICTION LOGIC (same steps as before: same column order, same encoder, same scaler)
def predict_one(r):
    X = pd.DataFrame([r])[columns]                          # same order as training
    X["Gender"] = encoder.transform(X["Gender"])            # same encoder
    scaled = scaler.transform(X)                            # same scaler
    prob = float(model.predict_proba(scaled)[0, 1])
    pred = int(model.predict(scaled)[0])
    return prob, pred

def get_level(prob):
    return "Low" if prob < 0.35 else "Moderate" if prob < 0.65 else "High"

# colours per level: (card background, accent, dark text, emoji)
STYLE = {"Low": ("#DCFCE7", "#16A34A", "#14532D", "✅"),
         "Moderate": ("#FEF9C3", "#EAB308", "#713F12", "⚠️"),
         "High": ("#FEE2E2", "#DC2626", "#7F1D1D", "🚨")}

def show(fig):
    st.pyplot(fig)
    plt.close(fig)

t1, t2, t3, t4 = st.tabs(["Prediction", "EDA", "Model info", "Recommendations"])

with t1:
    # ---- Input cards: two columns (About You + Lifestyle | Screen Habits) ----
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        with st.container(border=True, key="card_you"):
            st.markdown('<div class="sec-title">👤 Section 1: About You</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            age = c1.slider("🎂 Age", 15, 35, key="f_age")
            gender = c2.radio("🧑 Gender", list(encoder.classes_), horizontal=True, key="f_gender",
                              format_func=lambda g: f"{GENDER_ICON.get(str(g).title(), '🧑')} {g}")

        with st.container(border=True, key="card_life"):
            st.markdown('<div class="sec-title">🌙 Section 3: Lifestyle & Health</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            sleep = c1.slider("😴 Sleep (hours)", 3.0, 11.0, step=0.5, key="f_sleep")
            study = c2.slider("📚 Study (hours)", 0.0, 10.0, step=0.5, key="f_study")
            anxiety = c1.slider("😰 Anxiety level (1-10)", 1, 10, key="f_anxiety")
            academic = c2.slider("🎓 Academic score (%)", 35, 100, key="f_academic")

    with right_col:
        with st.container(border=True, key="card_screen"):
            st.markdown('<div class="sec-title">📱 Section 2: Your Screen Habits</div>', unsafe_allow_html=True)
            screen = st.slider("📱 Daily screen time (hours)", 1.0, 14.0, step=0.5, key="f_screen")
            # Live usage badge (updates as you move the slider)
            if screen > 8.0:
                badge = ("🔴 High daily usage compared to average", "#FEE2E2", "#7F1D1D")
            elif screen > 4.0:
                badge = ("🟡 Moderate daily usage", "#FEF9C3", "#713F12")
            else:
                badge = ("🟢 Healthy screen balance", "#DCFCE7", "#14532D")
            st.markdown(f'<span class="chip" style="background:{badge[1]}; color:{badge[2]};">{badge[0]}</span>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            social = c1.slider("💬 Social media (hours)", 0.0, 10.0, step=0.5, key="f_social")
            gaming = c2.slider("🎮 Gaming (hours)", 0.0, 6.0, step=0.5, key="f_gaming")
            pickups = st.slider("🔓 Phone unlocks per day", 5, 300, step=5, key="f_pickups")

    # Feature names must match the training columns exactly
    row = {"Age": age, "Gender": gender, "Daily_Screen_Time": screen,
           "Social_Media_Hours": social, "Gaming_Hours": gaming, "Sleep_Hours": sleep,
           "Study_Hours": study, "Phone_Pickups": pickups, "Anxiety_Level": anxiety,
           "Academic_Performance": academic}
    valid = row["Social_Media_Hours"] + row["Gaming_Hours"] <= row["Daily_Screen_Time"]

    # ---- Live snapshot strip ----
    st.markdown('<div class="live-title">⚡ Your day at a glance</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Active Screen", f"{screen:g} hrs")
    m2.metric("Social + Gaming", f"{social + gaming:.1f} hrs")
    m3.metric("Daily Unlocks", f"{pickups}x", help="About " + (f"{screen * 60 / pickups:.0f} min per unlock" if pickups else "n/a"))
    m4.metric("Sleep", f"{sleep:g} hrs")
    other = max(screen - social - gaming, 0)
    pc = lambda x: x / screen * 100
    st.markdown(
        f'<div class="split"><div style="width:{pc(min(social, screen)):.1f}%; background:#14B8A6;"></div>'
        f'<div style="width:{pc(min(gaming, max(screen - social, 0))):.1f}%; background:#F97316;"></div>'
        f'<div style="width:{pc(other):.1f}%; background:#94A3B8;"></div></div>'
        f'<div class="legend"><span><span class="dot" style="background:#14B8A6;"></span>Social media {social:g} h</span>'
        f'<span><span class="dot" style="background:#F97316;"></span>Gaming {gaming:g} h</span>'
        f'<span><span class="dot" style="background:#94A3B8;"></span>Everything else {other:g} h</span></div>',
        unsafe_allow_html=True)

    # Validation: shown live in red; the Predict button stays disabled until fixed
    if not valid:
        st.error("Social media + gaming cannot exceed total screen time. Lower one of them to continue.")
    else:
        st.caption("Rule: social media hours + gaming hours cannot be more than daily screen time.")

    b1, b2 = st.columns([3, 1])
    submitted = b1.button("Predict My Addiction Risk 🔍", type="primary", disabled=not valid)
    b2.button("🔄 Reset", on_click=reset_form)

    # PREDICTION LOGIC (runs only after a valid click)
    if submitted and valid:
        prob, pred = predict_one(row)
        st.session_state["result"] = (row, prob, pred)
        st.session_state["celebrate"] = (pred == 0 and get_level(prob) == "Low")

    result = st.session_state.get("result")

    # Step indicator (now we know whether a result exists)
    state = ["done", "done", "active"] if result else ["active", "todo", "todo"]
    steps_slot.markdown(
        f'<div class="steps"><div class="step {state[0]}">1️⃣ Fill Form</div><div class="arrow">→</div>'
        f'<div class="step {state[1]}">2️⃣ Predict</div><div class="arrow">→</div>'
        f'<div class="step {state[2]}">3️⃣ Get Tips</div></div>', unsafe_allow_html=True)

    if not result:
        st.info("Adjust the sliders above and press Predict. Your answers stay put so you can tweak them.")
    else:
        used, prob, pred = result
        level = get_level(prob)
        key = "Moderate" if (pred == 1 and level == "Low") else level   # keep card colour consistent with prediction
        bg, accent, dark, emoji = STYLE[key]
        label = "Addicted" if pred else "Not Addicted"

        if st.session_state.pop("celebrate", False):
            st.balloons()

        # Big result card
        st.markdown(
            f'<div class="result-card" style="background:{bg}; border-left:10px solid {accent};">'
            f'<div class="result-emoji">{emoji}</div><div>'
            f'<div class="result-title" style="color:{dark};">{label}</div>'
            f'<div class="result-sub" style="color:{dark};">{level} risk level, model probability {prob:.0%}</div>'
            f'</div></div>', unsafe_allow_html=True)

        # Three metric cards
        m1, m2, m3 = st.columns(3)
        for col, title, value in [(m1, "Prediction", label), (m2, "Addiction level", level),
                                  (m3, "Probability of addiction", f"{prob:.0%}")]:
            col.markdown(f'<div class="mcard"><div class="mlabel">{title}</div>'
                         f'<div class="mvalue" style="color:{accent};">{value}</div></div>',
                         unsafe_allow_html=True)

        # Coloured progress bar
        st.markdown(f'<div class="pbar"><div style="width:{prob * 100:.0f}%; background:{accent};"></div></div>',
                    unsafe_allow_html=True)

        # Gauge + comparison chart side by side (stack on mobile)
        g_col, c_col = st.columns(2)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            title={"text": "Addiction risk", "font": {"size": 20}},
            number={"suffix": "%", "font": {"size": 52, "color": accent}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#334155", "thickness": 0.3},
                   "bgcolor": "white", "borderwidth": 0,
                   "steps": [{"range": [0, 35], "color": "#86efac"},
                             {"range": [35, 65], "color": "#fde68a"},
                             {"range": [65, 100], "color": "#fca5a5"}],
                   "threshold": {"line": {"color": accent, "width": 5}, "thickness": 0.85, "value": prob * 100}}))
        gauge.update_layout(height=380, margin=dict(l=30, r=30, t=60, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", font={"color": "#0F172A"})
        g_col.plotly_chart(gauge)

        st.subheader("You compared with each group's average")
        cols = ["Daily_Screen_Time", "Social_Media_Hours", "Gaming_Hours", "Sleep_Hours", "Study_Hours"]
        means = df.groupby("Addicted")[cols].mean()
        names = [LABELS[c] for c in cols]
        comp_fig = go.Figure()
        comp_fig.add_trace(go.Bar(name="You", x=names, y=[used[c] for c in cols], marker_color="#0F766E",
                                  hovertemplate="%{x}<br>You: %{y:.1f} h<extra></extra>"))
        comp_fig.add_trace(go.Bar(name="Addicted (avg)", x=names, y=[means.loc[1, c] for c in cols],
                                  marker_color="#F97316", hovertemplate="%{x}<br>Addicted avg: %{y:.1f} h<extra></extra>"))
        comp_fig.add_trace(go.Bar(name="Not Addicted (avg)", x=names, y=[means.loc[0, c] for c in cols],
                                  marker_color="#22C55E", hovertemplate="%{x}<br>Not addicted avg: %{y:.1f} h<extra></extra>"))
        comp_fig.update_layout(barmode="group", height=380, yaxis_title="Hours",
                               margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        c_col.markdown("**You vs Addicted vs Not Addicted**")
        c_col.plotly_chart(comp_fig)

        # Expander 1: why this result
        with st.expander("🤔 Why did I get this result?"):
            imp = res["importance"]
            if isinstance(imp, pd.DataFrame):
                imp = imp.iloc[:, 0]
            top = [f for f in imp.sort_values(ascending=False).index
                   if f in used and f != "Gender" and f in df.columns
                   and pd.api.types.is_numeric_dtype(df[f])][:3]
            st.write("These are the features the model relies on most, and where your answers fall:")
            for f in top:
                yes = df.loc[df["Addicted"] == 1, f].mean()
                no = df.loc[df["Addicted"] == 0, f].mean()
                closer = "Addicted" if abs(used[f] - yes) < abs(used[f] - no) else "Not Addicted"
                st.markdown(f"- **{LABELS.get(f, f)}**: you entered **{used[f]:g}**. Average for Addicted is "
                            f"{yes:.1f} and for Not Addicted is {no:.1f}, so you are closer to the **{closer}** group.")
            if not top:
                st.write("Top factors could not be matched to your inputs.")

        # Expander 2: what-if (uses the same model pipeline, so nothing breaks)
        with st.expander("⏬ What happens if I reduce screen time?"):
            # Screen time must stay >= social + gaming, so cap the reduction
            room = used["Daily_Screen_Time"] - used["Social_Media_Hours"] - used["Gaming_Hours"]
            max_cut = min(4.0, int(room * 2) / 2)
            if max_cut < 0.5:
                st.info("Your screen time equals social media + gaming, so reduce one of those first.")
            else:
                cut = 0.5 if max_cut == 0.5 else st.slider("Hours to cut from daily screen time", 0.5, max_cut,
                                                           min(1.0, max_cut), 0.5)
                what_if = dict(used)
                what_if["Daily_Screen_Time"] = used["Daily_Screen_Time"] - cut
                new_prob, _ = predict_one(what_if)
                w1, w2 = st.columns(2)
                w1.metric("Current probability", f"{prob:.0%}")
                w2.metric(f"If you cut {cut:g} h", f"{new_prob:.0%}",
                          delta=f"{(new_prob - prob) * 100:+.0f} points", delta_color="inverse")
                st.caption("This is the model's estimate, only changing screen time. It is not a guarantee.")

    # Feature importance (all users)
    st.subheader("What the model relies on (all users)")
    imp_data = res["importance"]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.YlGnBu([0.35 + 0.6 * i / max(len(imp_data) - 1, 1) for i in range(len(imp_data))])
    imp_data.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("Drop in F1 when the feature is shuffled")
    sns.despine(ax=ax)
    show(fig)

with t2:
    st.subheader("📊 Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Records", len(df))
    b.metric("Features", len(columns))
    c.metric("Addicted", f"{df['Addicted'].mean():.0%}")
    st.dataframe(df.head())
    data = df.assign(Group=df["Addicted"].map({0: "Not Addicted", 1: "Addicted"}))
    left, right = st.columns(2)
    for i, col in enumerate(["Daily_Screen_Time", "Sleep_Hours", "Age", "Social_Media_Hours"]):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.boxplot(data=data, x="Group", y=col, order=["Not Addicted", "Addicted"],
                    palette=["#22C55E", "#F97316"], ax=ax)
        ax.set_title(f"{col.replace('_', ' ')} vs addiction")
        sns.despine(ax=ax)
        with (left if i % 2 == 0 else right):
            show(fig)

with t3:
    st.subheader("🤖 Model comparison")
    table = res["table"]
    st.dataframe(table, hide_index=True)
    st.success(f"Best model: {res['best']} (top cross-validated F1 group, then highest Recall for Addicted)")
    st.bar_chart(table.set_index("Model")[["Recall", "F1", "ROC-AUC"]], stack=False,
                 color=["#0F766E", "#F97316", "#6366F1"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in res["details"].items():
        ax.plot(d["fpr"], d["tpr"], label=name, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend()
    sns.despine(ax=ax)
    show(fig)
    name = st.selectbox("Details for model", list(res["details"]))
    left, right = st.columns(2)
    fig, ax = plt.subplots(figsize=(4, 3))
    labels = ["Not Addicted", "Addicted"]
    sns.heatmap(res["details"][name]["cm"], annot=True, fmt="d", cmap="GnBu",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual")
    with left:
        show(fig)
    right.code(res["details"][name]["report"])

with t4:
    st.subheader("💡 Personal tips")
    if not result:
        st.info("Submit the form first to get personal tips.")
    else:
        u, prob, _ = result
        tips = []   # (is_warning, text)
        if u["Daily_Screen_Time"] > 6: tips.append((False, "📱 Set daily app limits and aim to cut screen time by 1 hour this week."))
        if u["Social_Media_Hours"] > 3: tips.append((False, "💬 Check social media at two or three fixed times a day."))
        if u["Gaming_Hours"] > 2: tips.append((False, "🎮 Set a gaming stop time and finish study first."))
        if u["Sleep_Hours"] < 7: tips.append((False, "😴 Keep the phone away for 30-60 minutes before a fixed bedtime."))
        if u["Phone_Pickups"] > 100: tips.append((False, "🔕 Turn off non-essential notifications and use Focus mode."))
        if u["Anxiety_Level"] >= 7: tips.append((True, "😰 Your anxiety rating is high. Consider talking to a counsellor or doctor."))
        if prob >= 0.65: tips.append((True, "🌿 Digital detox: keep meals and the first hour of the day phone-free."))
        if not tips:
            tips = [(False, "🌟 Your habits look balanced. Keep them up.")]
        for warn, tip in tips:
            st.markdown(f'<div class="tip {"warn" if warn else ""}">{tip}</div>', unsafe_allow_html=True)
    st.caption("This is a student project, not a medical diagnosis.")