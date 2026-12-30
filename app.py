"""FlowIQ research dashboard — interface v2. Engine unchanged."""
import datetime as dt
import pandas as pd
import plotly.express as px
import streamlit as st

from engine import train_forecaster, predict_patient_demand, run_flowiq

st.set_page_config(page_title="FlowIQ | Hospital resource planning", page_icon="✚",
                   layout="wide", initial_sidebar_state="expanded")

NAVY, TEAL, MUTED, BORDER = "#142E49", "#087F82", "#53697A", "#DCE6ED"

st.markdown("""
<style>
:root { --flow-navy:#142E49; --flow-teal:#087F82; --flow-ink:#142E49;
 --flow-muted:#53697A; --flow-border:#DCE6ED; --flow-bg:#F3F7FA; }
.stApp {background:var(--flow-bg);}
[data-testid="stHeader"] {background:rgba(243,247,250,.96);}
[data-testid="stMainBlockContainer"], .block-container {max-width:1420px;padding-top:2.5rem;padding-bottom:2.5rem;}
[data-testid="stSidebar"] {background:#FFFFFF;border-right:1px solid var(--flow-border);}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1.4rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.70rem;}
[data-testid="stSidebar"] [data-testid="stForm"] {border:0;padding:0;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-weight:600;color:var(--flow-navy);font-size:.88rem;}
[data-testid="stSidebar"] .stMarkdown p {margin-bottom:.2rem;}
[data-testid="stFormSubmitButton"] button {background:var(--flow-teal)!important;color:#fff!important;
 border:1px solid var(--flow-teal)!important;font-weight:700;min-height:46px;border-radius:9px;}
[data-testid="stFormSubmitButton"] button:hover {background:#066668!important;}
[data-testid="stFormSubmitButton"] button p {color:#fff!important;}
[data-testid="stMetric"] {background:white;border:1px solid var(--flow-border);
 border-radius:12px;padding:16px 18px;min-height:112px;box-shadow:0 2px 7px #142E4908;}
[data-testid="stMetricLabel"] {color:var(--flow-muted);}
[data-testid="stMetricValue"] {font-weight:700;color:var(--flow-navy);font-variant-numeric:tabular-nums;}
[data-testid="stMetricDelta"] {color:var(--flow-teal)!important;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--flow-border);}
[data-testid="stTabs"] [role="tab"] {font-weight:600;font-size:1rem;color:var(--flow-muted);}
[data-testid="stTabs"] [aria-selected="true"] {color:var(--flow-teal);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:var(--flow-teal);}
[data-testid="stPlotlyChart"] {background:white;border:1px solid var(--flow-border);
 border-radius:12px;overflow:hidden;padding:8px;}
[data-testid="stDownloadButton"] button {border-color:#087F82;color:#087F82;font-weight:600;}
h1,h2,h3,h4 {color:var(--flow-navy)!important;letter-spacing:-.025em;}
.flow-brand {display:flex;align-items:center;gap:12px;margin:0 0 7px;}
.flow-mark {height:44px;width:44px;display:flex;align-items:center;justify-content:center;
 background:var(--flow-teal);color:white;border-radius:12px;font-size:24px;font-weight:800;}
.flow-name {font-size:27px;font-weight:800;letter-spacing:-1.2px;color:var(--flow-navy);line-height:1.05;}
.flow-name em {color:var(--flow-teal);font-style:normal;}
.flow-tag {font-size:13px;line-height:1.4;color:var(--flow-muted);margin-top:4px;}
.flow-hero {background:linear-gradient(116deg,#142E49,#184358);border-radius:16px;
 padding:26px 31px;color:white;box-shadow:0 7px 20px #142E491A;margin-bottom:2px;}
.flow-hero .flow-kicker {color:#A9DADC;font-weight:700;font-size:13px;margin-bottom:10px;letter-spacing:.07em;text-transform:uppercase;}
.flow-hero h1 {font-size:clamp(1.85rem,3vw,2.7rem);line-height:1.12;color:white!important;margin:0 0 10px;padding:0;letter-spacing:-.05em;}
.flow-hero p {font-size:1rem;color:#E0EEF1;line-height:1.6;max-width:780px;margin:0;}
.flow-notice {border:1px solid #C4DEDF;border-left:4px solid #087F82;background:#E8F4F4;
 border-radius:8px;padding:12px 15px;color:#24565D;font-size:.92rem;line-height:1.55;}
.flow-section-title {font-size:.8rem;font-weight:750;color:#53697A;letter-spacing:.08em;text-transform:uppercase;margin:12px 0 0;}
.flow-card {background:#FFFFFF;border:1px solid var(--flow-border);border-radius:12px;padding:20px;min-height:135px;}
.flow-card .label {font-size:.87rem;color:var(--flow-muted);margin-bottom:6px;font-weight:600;}
.flow-card .big {font-size:2rem;font-weight:750;color:var(--flow-navy);line-height:1.15;font-variant-numeric:tabular-nums;}
.flow-card .small {font-size:.87rem;color:var(--flow-muted);margin-top:8px;line-height:1.4;}
.flow-card.selected {border:1px solid #A6CDCD;background:#EAF5F5;}
.flow-card.selected .big {color:#087F82;}
.flow-empty {border:1px dashed #BCD0DC;background:#FFFFFF;border-radius:12px;padding:22px;}
.flow-empty strong {color:var(--flow-navy);}
.flow-empty p {color:var(--flow-muted);margin:8px 0 0;}
.flow-foot {font-size:.85rem;color:#53697A;margin-top:20px;line-height:1.5;}
@media(max-width:700px) {
 .flow-hero {padding:22px;}
 [data-testid="stMainBlockContainer"],.block-container {padding-left:1rem;padding-right:1rem;}
 [data-testid="stMetric"] {min-height:unset;}
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_forecaster():
    return train_forecaster()

model, evidence = get_forecaster()

def section_label(text):
    st.markdown(f'<div class="flow-section-title">{text}</div>', unsafe_allow_html=True)

def chart_style(fig, height=300, x_title=None, y_title=None):
    fig.update_layout(
        height=height, margin=dict(l=22,r=22,t=18,b=10), font=dict(color=NAVY,size=13),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title=x_title, yaxis_title=y_title, hoverlabel=dict(bgcolor="#FFFFFF")
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER, automargin=True)
    fig.update_yaxes(gridcolor="#E6EDF2", zeroline=False, automargin=True)
    return fig

def show_chart(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar":False,"responsive":True})

def duration(minutes):
    return f"{minutes:,.1f} min"

def time_card(label, minutes, note, selected=False):
    st.markdown(f"""<div class="flow-card{' selected' if selected else ''}">
    <div class="label">{label}</div><div class="big">{duration(minutes)}</div>
    <div class="small">{note}</div></div>""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="flow-brand"><div class="flow-mark">✚</div>
    <div><div class="flow-name">Flow<em>IQ</em></div>
    <div class="flow-tag">Resource intelligence</div></div></div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Planning settings")
    st.caption("Adjust the settings, then run an analysis.")
    with st.form("planning"):
        submitted = st.form_submit_button("Run resource analysis", type="primary", width="stretch")
        section_label("Forecast")
        start = st.date_input("Forecast start", dt.date(2027,1,1))
        days = st.slider("Planning horizon (days)",1,14,7)
        section_label("Current capacity")
        dcol, bcol = st.columns(2)
        doctors = dcol.number_input("Doctors",1,40,4,step=1)
        beds = bcol.number_input("Inpatient beds",1,200,30,step=1)
        spaces = st.number_input("ER treatment spaces",1,100,15,step=1)
        section_label("Resource search")
        budget = st.number_input("Additional budget (units)",0,50000,15000,step=500)
        mode_label = st.selectbox("Optimization strategy",["Uncertainty-aware","Standard"],
            help="Uncertainty-aware minimizes worst mean ER time across expected demand, +10% and +20%; standard ranks by expected mean ER time.")
        with st.expander("Advanced assumptions"):
            admission = st.slider("Admission probability (%)",0,50,15)
            stay = st.number_input("Average inpatient stay (hours)",1.0,240.0,48.0,step=1.0)
            doctor_time = st.number_input("Average assessment (min)",1.0,120.0,15.0,step=1.0)
            doctor_cost = st.number_input("Cost per additional doctor",1,100000,1000,step=100)
            bed_cost = st.number_input("Cost per additional inpatient bed",1,100000,500,step=100)
            space_cost = st.number_input("Cost per additional ER space",1,100000,750,step=100)
            st.caption("Illustrative cost units, not prices. Three fixed random seeds per demand scenario.")
    st.caption("TKS Healthcare AI · Aanya Sidhu")

params = dict(start_date=start,days=days,base_doctors=int(doctors),base_beds=int(beds),
    base_spaces=int(spaces),budget=int(budget),doctor_cost=int(doctor_cost),bed_cost=int(bed_cost),
    space_cost=int(space_cost),admission_rate=admission/100,average_stay_hours=stay,
    average_doctor_minutes=doctor_time,mode="uncertainty-aware" if mode_label=="Uncertainty-aware" else "standard")

st.markdown("""
<div class="flow-hero">
<div class="flow-kicker">FlowIQ · Healthcare AI research prototype</div>
<h1>Hospital resource planning</h1>
<p>Forecast patient demand and explore how staffing, inpatient beds and emergency treatment capacity affect simulated patient flow.</p>
</div>
<div class="flow-foot">Created by Aanya Sidhu · The Knowledge Society (TKS)</div>
""",unsafe_allow_html=True)
st.markdown("""
<div class="flow-notice"><strong>Research simulation only.</strong> Uses historical attendance data and hypothetical service assumptions; not validated for live hospital decisions.</div>
""",unsafe_allow_html=True)
plan, validation, methods = st.tabs(["Resource planner","Forecast model","Method & limitations"])

with plan:
    if submitted:
        progress_bar = st.progress(0,text="Forecasting demand and evaluating feasible resource plans…")
        try:
            result = run_flowiq(model,**params,progress=lambda p,s:progress_bar.progress(p,text=s))
            st.session_state["result"] = result
            st.session_state["params"] = params.copy()
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}. Previous completed results, if any, are retained.")
        finally:
            progress_bar.empty()

    shown_params = st.session_state.get("params",params)
    result = st.session_state.get("result")
    forecast = result["forecast"] if result is not None else predict_patient_demand(model,start,days)
    st.subheader("Demand forecast")
    st.caption(f"{forecast['Date'].iloc[0]:%b %d, %Y} – {forecast['Date'].iloc[-1]:%b %d, %Y} · Calendar-based estimate")
    a,b,c = st.columns(3)
    a.metric("Predicted arrivals",f"{forecast['Predicted arrivals'].sum():,}")
    b.metric("Average per day",f"{forecast['Predicted arrivals'].mean():.0f}")
    c.metric("Peak daily arrivals",f"{forecast['Predicted arrivals'].max():,}")
    fig = px.bar(forecast,x="Date",y="Predicted arrivals",color_discrete_sequence=[TEAL],
                 labels={"Predicted arrivals":"Patients"},hover_data={"Date":"|%b %d, %Y"})
    fig.update_traces(marker_line_width=0,hovertemplate="%{x|%b %d}<br>%{y} predicted arrivals<extra></extra>")
    fig.update_layout(bargap=.34)
    fig.update_xaxes(tickformat="%a, %b %d")
    show_chart(chart_style(fig,270,y_title="Patients"))

    if result is None:
        st.markdown("""
        <div class="flow-empty"><strong>Explore a resource plan</strong>
        <p>Choose your current hospital capacity and illustrative budget in the planning settings, then select <strong>Run resource analysis</strong> to compare feasible configurations.</p></div>
        """,unsafe_allow_html=True)
    else:
        st.divider()
        st.subheader("Resource analysis")
        strategy = "Uncertainty-aware" if result["mode"]=="uncertainty-aware" else "Standard"
        st.caption(f"Last completed analysis · {strategy} · {len(result['configurations'])} feasible configurations · {len(result['simulation_results']):,} simulations · Budget: {shown_params['budget']:,} units")
        base,best = result["baseline"],result["best_configuration"]
        st.markdown("#### Best-performing evaluated plan")
        cells=st.columns(4)
        for cell,field,title in zip(cells,["Doctors","Inpatient beds","ER spaces","Additional cost"],
                                  ["Doctors","Inpatient beds","ER treatment spaces","Additional cost (units)"]):
            change=int(best[field]-base[field])
            cell.metric(title,f"{int(best[field]):,}",
                delta=f"+{change:,} from baseline" if field!="Additional cost" else None,delta_color="off")
        st.caption("Selected from the evaluated search space using your chosen ranking strategy; not an operational recommendation.")
        st.markdown("#### Expected-demand comparison")
        ca,cb,cc = st.columns(3)
        with ca:
            time_card("Current mean ER time",base["Expected ER time"],f"{base['Expected ER time']/60:,.1f} hours")
        with cb:
            time_card("Selected mean ER time",best["Expected ER time"],f"{best['Expected ER time']/60:,.1f} hours",True)
        with cc:
            st.markdown(f"""<div class="flow-card selected"><div class="label">Modeled reduction</div>
              <div class="big">{result['expected_reduction']:.1f}%</div>
              <div class="small">Expected demand only</div></div>""",unsafe_allow_html=True)
        st.caption("Mean ER time includes entry waiting, assessment and boarding. This is not simply wait-to-see-a-doctor. A severely overloaded hypothetical baseline can produce large reductions; these are not observed clinical results.")

        rows=[]
        stages=[]
        raw=result["simulation_results"]
        for label,config in [("Current resources",base),("Selected plan",best)]:
            selected=raw.copy()
            for field in ["Doctors","Inpatient beds","ER spaces","Additional cost"]:
                selected=selected[selected[field]==config[field]]
            for multiplier,group in selected.groupby("Demand multiplier"):
                rows.append({"Configuration":label,"Demand scenario":"Expected" if multiplier==1 else f"+{round((multiplier-1)*100)}%",
                    "Mean ER time (min)":group["Average ER time"].mean()})
                if multiplier==1:
                    for name,field in [("Treatment space wait","Average treatment space wait"),("Doctor wait","Average doctor wait"),("Boarding (admitted only)","Average boarding time")]:
                        stages.append({"Configuration":label,"Stage":name,"Mean wait (min)":group[field].mean()})
        comp=pd.DataFrame(rows)
        st.markdown("#### Demand resilience")
        f=px.bar(comp,x="Demand scenario",y="Mean ER time (min)",color="Configuration",barmode="group",
            color_discrete_map={"Current resources":"#A5B8C9","Selected plan":TEAL},
            category_orders={"Demand scenario":["Expected","+10%","+20%"]})
        f.update_traces(marker_line_width=0)
        show_chart(chart_style(f,310,y_title="Mean ER time (min)"))
        if result["mode"]=="uncertainty-aware":
            st.caption("Stress test: expected arrivals, 10% higher demand and 20% higher demand; each scenario averaged across three simulated runs.")
        else:
            st.caption("Standard mode tests expected demand only. Choose uncertainty-aware mode to evaluate demand surges.")
        st.markdown("#### Where patients wait")
        wait_df=pd.DataFrame(stages)
        w=px.bar(wait_df,x="Stage",y="Mean wait (min)",color="Configuration",barmode="group",
            color_discrete_map={"Current resources":"#A5B8C9","Selected plan":TEAL})
        show_chart(chart_style(w,310,y_title="Mean wait (min)"))
        st.caption("Expected-demand averages. Boarding is calculated for admitted patients only, so these stage means cannot be added to obtain mean ER time.")

        st.markdown("#### Cost and performance")
        ranked=result["ranked"]
        objective="Worst scenario ER time" if result["mode"]=="uncertainty-aware" else "Expected ER time"
        chart_data=ranked.copy()
        chart_data["Configuration"]="Other feasible plan"
        chart_data.loc[chart_data["Additional cost"]==0,"Configuration"]="Current resources"
        chart_data.loc[0,"Configuration"]="Selected plan" if best["Additional cost"]>0 else "Current / selected plan"
        f=px.scatter(chart_data,x="Additional cost",y=objective,color="Configuration",
            color_discrete_map={"Other feasible plan":"#A0B3C6","Selected plan":TEAL,"Current resources":"#D29D55","Current / selected plan":TEAL},
            hover_data=["Doctors","Inpatient beds","ER spaces","Expected ER time"])
        f.update_traces(marker=dict(size=9,opacity=.85,line=dict(width=.5,color="#FFFFFF")))
        show_chart(chart_style(f,340,x_title="Additional cost (budget units)",y_title=objective+" (min)"))
        st.caption("Lower is better. Each point represents one evaluated resource configuration.")
        with st.expander("View all ranked configurations", expanded=True):
            st.dataframe(ranked.round(2),hide_index=True,width="stretch")
            st.download_button("Download configuration results (CSV)",ranked.to_csv(index=False),
                file_name="flowiq_configuration_results.csv",mime="text/csv")

with validation:
    st.subheader("Historical forecasting evaluation")
    st.caption("DAVIS hospital · 2014–2016 · Chronological 80/20 evaluation")
    a,b,c=st.columns(3)
    a.metric("Historical-average MAE",f"{evidence['baseline_mae']:.2f}")
    b.metric("Random Forest MAE",f"{evidence['forest_mae']:.2f}")
    c.metric("Error reduction",f"{evidence['improvement']:.2f}%")
    st.write(f"The model learns from the first {evidence['train']} records and is assessed on the next {evidence['test']} records. Mean absolute error (MAE) measures how far daily predictions are from actual arrivals, in patients.")
    held=evidence["heldout"]
    f=px.line(held,x="Date",y=["Actual","Random Forest","Historical average"],
              color_discrete_sequence=["#53697A",TEAL,"#D29D55"],
              labels={"value":"Patient arrivals","variable":"Series"})
    f.update_layout(hovermode="x unified")
    show_chart(chart_style(f,430,y_title="Daily patient arrivals"))
    st.caption("The final forecast model is retrained on all available records. Later-date predictions are illustrations, not validated forecasts.")

with methods:
    st.subheader("How FlowIQ works")
    st.markdown("""
**1. Forecast demand.** A 100-tree Random Forest learns calendar-based attendance patterns from 1,096 historical DAVIS records.

**2. Simulate patient flow.** SimPy represents patients competing for emergency treatment spaces, doctors and inpatient beds. Admitted patients continue occupying an ER space until an inpatient bed opens.

**3. Search feasible plans.** All evaluated configurations add 0–4 doctors, 0–50 inpatient beds (steps of five) and 0–15 ER spaces (steps of five), within an illustrative budget.

**4. Rank configurations.** Standard mode minimizes expected mean ER time. Uncertainty-aware mode minimizes the worst scenario's mean ER time across expected demand, +10% and +20%, with mean time and cost as tie-breakers.
""")
    st.subheader("Limits")
    st.markdown("""
- Historical, single-hospital data; no live data, patient-level records or clinical decisions.
- Hypothetical capacities, service durations, admission probabilities and costs. Arrivals are uniform within each day.
- Simulation starts with empty resources, with no existing inpatient occupancy, and follows scheduled arrivals until their simulated ER departures. No triage, shift schedules, diagnostics, staffing dependencies or discharge delays are modeled.
- Three random seeds per configuration reduce random variation but do not establish real-world validity.
- Use only for educational what-if analysis. Real operational use requires contemporary data, calibration, clinical and operational expert review, and validation.
""")
    st.markdown("**Original data:** [Emergency department forecasting dataset](https://github.com/forecastingEDs/Feature-engineering-and-machine-learning-algorithms)")
    st.markdown("**Simulation inspiration:** [Beatrice Bon — Patient Flow Modeling in Hospital Emergency Departments with DES](https://github.com/BeatriceBon/Patient-Flow-Modeling-in-Hospital-Emergency-Departments-with-DES)")
