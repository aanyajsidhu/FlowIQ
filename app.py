import datetime as dt
import pandas as pd
import plotly.express as px
import streamlit as st

from engine import train_forecaster, predict_patient_demand, run_flowiq

st.set_page_config(page_title="FlowIQ | Hospital resource planning", page_icon="➕",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top: 2.1rem; max-width: 1400px;}
[data-testid="stSidebar"] {border-right:1px solid #dce5ed}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce5ed;
 border-radius:12px;padding:15px 18px;}
[data-testid="stMetricLabel"] {color:#53697a;}
[data-testid="stMetricValue"] {font-weight:700;color:#172b42;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color:#dce5ed;}
.stButton button {font-weight:650; min-height:44px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_forecaster():
    return train_forecaster()

model, evidence = get_forecaster()

st.sidebar.markdown("## FlowIQ")
st.sidebar.caption("Hospital resource planning")
st.sidebar.markdown("### Planning inputs")
with st.sidebar.form("planning"):
    start = st.date_input("Forecast start", dt.date(2027, 1, 1))
    days = st.slider("Planning horizon (days)", 1, 14, 7)
    st.markdown("**Current resources**")
    doctors = st.number_input("Doctors", 1, 40, 4, step=1)
    beds = st.number_input("Inpatient beds", 1, 200, 30, step=1)
    spaces = st.number_input("ER treatment spaces", 1, 100, 15, step=1)
    budget = st.number_input("Additional budget (units)", 0, 50000, 15000, step=500)
    mode_label = st.radio("Optimization strategy",
                          ["Uncertainty-aware", "Standard"],
                          help="Uncertainty-aware minimizes the worst mean ER time across expected demand, +10% and +20%. Standard minimizes expected mean ER time.")
    with st.expander("Simulation assumptions"):
        admission = st.slider("Admission probability (%)", 0, 50, 15)
        stay = st.number_input("Average inpatient stay (hours)", 1.0, 240.0, 48.0, step=1.0)
        doctor_time = st.number_input("Average assessment (min)", 1.0, 120.0, 15.0, step=1.0)
        doctor_cost = st.number_input("Cost per additional doctor", 1, 100000, 1000, step=100)
        bed_cost = st.number_input("Cost per additional inpatient bed", 1, 100000, 500, step=100)
        space_cost = st.number_input("Cost per additional ER space", 1, 100000, 750, step=100)
        st.caption("All costs are illustrative budget units, not prices. Each configuration is tested with three fixed random seeds.")
    submitted = st.form_submit_button("Run resource analysis", type="primary", width="stretch")

params = dict(start_date=start, days=days, base_doctors=int(doctors), base_beds=int(beds),
              base_spaces=int(spaces), budget=int(budget), doctor_cost=int(doctor_cost),
              bed_cost=int(bed_cost), space_cost=int(space_cost), admission_rate=admission/100,
              average_stay_hours=stay, average_doctor_minutes=doctor_time,
              mode="uncertainty-aware" if mode_label == "Uncertainty-aware" else "standard")

st.title("Hospital resource planning")
st.caption("Aanya Sidhu · TKS Healthcare AI Create · Research prototype")
st.info("Simulation only. Historical attendance data and hypothetical service assumptions are not validated for live hospital decisions.")
plan, validation, methods = st.tabs(["Resource planner", "Forecast model", "Method & limitations"])

with plan:
    if submitted:
        progress_bar = st.progress(0, text="Forecasting demand and evaluating resource configurations…")
        try:
            result = run_flowiq(model, **params, progress=lambda p, s: progress_bar.progress(p, text=s))
            st.session_state["result"] = result
            st.session_state["params"] = params.copy()
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")
        finally:
            progress_bar.empty()

    shown_params = st.session_state.get("params", params)
    result = st.session_state.get("result")
    forecast = result["forecast"] if result is not None else predict_patient_demand(model, start, days)
    st.subheader("Demand forecast")
    st.caption(f"{forecast['Date'].iloc[0]:%b %d, %Y} – {forecast['Date'].iloc[-1]:%b %d, %Y} · Calendar-based estimate")
    a, b, c = st.columns(3)
    a.metric("Predicted arrivals", f"{forecast['Predicted arrivals'].sum():,}")
    b.metric("Average per day", f"{forecast['Predicted arrivals'].mean():.0f}")
    c.metric("Peak daily arrivals", f"{forecast['Predicted arrivals'].max():,}")
    fig = px.bar(forecast, x="Date", y="Predicted arrivals", color_discrete_sequence=["#0D9488"])
    fig.update_layout(height=300, margin=dict(l=10,r=10,t=15,b=5), xaxis_title=None,
                      yaxis_title="Patients", plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(tickformat="%b %d")
    st.plotly_chart(fig, width="stretch")
    if result is None:
        st.markdown("### Test a resource plan")
        st.write("Set the current capacities and available budget on the left, then run the analysis. FlowIQ will simulate patient flow under each feasible configuration and compare the results.")
    else:
        st.divider()
        st.subheader("Resource plan with lowest evaluated objective")
        st.caption(f"{result['mode'].replace('-', ' ').title()} · {len(result['configurations'])} feasible configurations · {len(result['simulation_results']):,} simulations · Cost limit {shown_params['budget']:,} units")
        base, best = result["baseline"], result["best_configuration"]
        cells = st.columns(4)
        for cell, field, title in zip(cells, ["Doctors", "Inpatient beds", "ER spaces", "Additional cost"],
                                      ["Doctors", "Inpatient beds", "ER treatment spaces", "Additional cost (units)"]):
            change = int(best[field]-base[field])
            cell.metric(title, f"{int(best[field]):,}", delta=f"+{change:,}" if field!="Additional cost" else None,
                        delta_color="off")
        col_a, col_b = st.columns(2)
        col_a.metric("Current mean ER time", f"{base['Expected ER time']:.1f} min")
        col_b.metric("Selected mean ER time", f"{best['Expected ER time']:.1f} min",
                     f"{result['expected_reduction']:.1f}% lower", delta_color="off")
        st.caption("Expected demand only. ER time includes entry waits, assessment and boarding; it is not just wait-to-see-a-doctor.")
        rows = []
        raw = result["simulation_results"]
        for label, config in [("Current resources", base), ("Selected plan", best)]:
            selected = raw.copy()
            for field in ["Doctors", "Inpatient beds", "ER spaces", "Additional cost"]:
                selected = selected[selected[field] == config[field]]
            for multiplier, group in selected.groupby("Demand multiplier"):
                rows.append({"Configuration": label,
                             "Demand scenario": "Expected" if multiplier == 1 else f"+{round((multiplier-1)*100)}%",
                             "Mean ER time (min)": group["Average ER time"].mean()})
        comp = pd.DataFrame(rows)
        f = px.bar(comp, x="Demand scenario", y="Mean ER time (min)", color="Configuration",
                   barmode="group", color_discrete_map={"Current resources":"#94A3B8","Selected plan":"#0D9488"})
        f.update_layout(height=325, margin=dict(l=10,r=10,t=10,b=10), legend_title_text="")
        st.markdown("### Demand scenarios")
        st.plotly_chart(f,width="stretch")
        st.markdown("### Cost and performance")
        ranked = result["ranked"]
        objective = "Worst scenario ER time" if result["mode"] == "uncertainty-aware" else "Expected ER time"
        chart_data = ranked.copy()
        chart_data["Configuration"] = "Other feasible plan"
        chart_data.loc[0,"Configuration"] = "Selected plan"
        chart_data.loc[chart_data["Additional cost"]==0,"Configuration"]="Current resources"
        f = px.scatter(chart_data, x="Additional cost", y=objective, color="Configuration",
                       color_discrete_map={"Other feasible plan":"#64748B","Selected plan":"#0D9488","Current resources":"#D97706"},
                       hover_data=["Doctors","Inpatient beds","ER spaces","Expected ER time"],
                       labels={"Additional cost":"Additional cost (units)", objective:"Ranking objective (minutes)"})
        f.update_traces(marker=dict(size=9))
        f.update_layout(height=340,margin=dict(l=10,r=10,t=10,b=10),legend_title_text="")
        st.plotly_chart(f,width="stretch")
        st.markdown("### Ranked configurations")
        st.dataframe(ranked.round(2), hide_index=True, width="stretch")
        st.download_button("Download configuration results (CSV)", ranked.to_csv(index=False),
                           file_name="flowiq_configuration_results.csv", mime="text/csv")
        st.caption("Large improvements may reflect a severely overloaded hypothetical baseline. They must not be interpreted as real reductions in wait times.")

with validation:
    st.subheader("Historical forecasting evaluation")
    a,b,c=st.columns(3)
    a.metric("Baseline MAE", f"{evidence['baseline_mae']:.2f}")
    b.metric("Random Forest MAE", f"{evidence['forest_mae']:.2f}")
    c.metric("Error reduction", f"{evidence['improvement']:.2f}%")
    st.write(f"Trained on the first {evidence['train']} records and evaluated on the following {evidence['test']} records. MAE is average absolute error in patients per day.")
    held = evidence["heldout"]
    f=px.line(held,x="Date",y=["Actual","Random Forest","Historical average"],
              color_discrete_sequence=["#64748B","#0D9488","#D97706"],
              labels={"value":"Patient arrivals","variable":"Series"})
    f.update_layout(height=420,legend_title_text="",hovermode="x unified",margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(f,width="stretch")
    st.caption("Historical DAVIS dataset (2014–2016). Forecast model is retrained on all available records after held-out evaluation; later-date predictions are illustrations, not validated forecasts.")

with methods:
    st.subheader("How FlowIQ works")
    st.markdown("""
1. **Forecast:** A 100-tree Random Forest learns daily attendance patterns from calendar features in 1,096 historical DAVIS records.
2. **Simulate:** SimPy represents patients competing for treatment spaces, doctors and inpatient beds. Admitted patients continue occupying ER space until a bed opens.
3. **Search:** All feasible configurations add 0–4 doctors, 0–50 inpatient beds (steps of five) and 0–15 ER spaces (steps of five), within the chosen illustrative budget.
4. **Rank:** Standard mode minimizes mean ER time at expected demand. Uncertainty-aware mode minimizes the worst scenario's mean ER time (expected, +10% or +20%), with mean time and cost as tie-breakers.
""")
    st.subheader("Limits")
    st.markdown("""
- Single-hospital, historical attendance data; no live data, patient-level records or clinical decisions.
- Hypothetical staffing and costs, stays, admissions, and assessment times. Arrivals are uniform within each day.
- Simulation starts with empty resources, with no existing inpatient occupancy, and follows scheduled arrivals until their simulated ER departures. No triage, shift schedules, diagnostics, staffing dependencies, or discharge delays are modeled.
- Three seeds per configuration reduce random variation but do not establish real-world validity.
- Use only for educational what-if analysis. Real operational use requires contemporary data, calibration, clinical and operational expert review, and validation.
""")
    st.markdown("**Original data:** [Feature-engineering-and-machine-learning-algorithms](https://github.com/forecastingEDs/Feature-engineering-and-machine-learning-algorithms)")
    st.markdown("**Simulation inspiration:** [BeatriceBon — Patient Flow Modeling in Hospital Emergency Departments with DES](https://github.com/BeatriceBon/Patient-Flow-Modeling-in-Hospital-Emergency-Departments-with-DES)")
