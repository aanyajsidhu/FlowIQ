"""FlowIQ reusable research engine, extracted from Aanya Sidhu's Create notebook."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import simpy
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

DATA = Path(__file__).with_name("davis_arrivals.csv")

def create_features(dates):
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)

    features = pd.DataFrame({
        "day_of_month": dates.dt.day,
        "month": dates.dt.month,
        "day_of_week": dates.dt.dayofweek
    })

    # Individual weekday indicators
    for day in range(7):
        features[f"weekday_{day}"] = (
            dates.dt.dayofweek == day
        ).astype(int)

    # Individual month indicators
    for month in range(1, 13):
        features[f"month_{month}"] = (
            dates.dt.month == month
        ).astype(int)

    return features


def generate_custom_patients(
    forecast,
    admission_rate=0.15,
    average_stay_hours=48,
    average_doctor_minutes=15,
    seed=42
):
    rng = np.random.default_rng(seed)
    patients = []

    for day_index, demand in enumerate(
        forecast["Predicted arrivals"]
    ):
        arrivals = np.sort(
            rng.uniform(0, 1440, size=int(demand))
        )

        for arrival in arrivals:
            patients.append({
                "arrival": float(arrival + day_index * 1440),
                "doctor_time": rng.exponential(
                    average_doctor_minutes
                ),
                "needs_admission": bool(
                    rng.random() < admission_rate
                ),
                "inpatient_stay": rng.exponential(
                    average_stay_hours * 60
                )
            })

    return patients


def simulate_hospital(patients, doctor_count, bed_count, er_capacity):

    env = simpy.Environment()

    doctors = simpy.Resource(env, capacity=doctor_count)
    inpatient_beds = simpy.Resource(env, capacity=bed_count)
    er_spaces = simpy.Resource(env, capacity=er_capacity)

    er_times = []
    boarding_times = []
    doctor_waits = []
    space_waits = []

    def inpatient_care(duration, bed_request):
        yield env.timeout(duration)
        inpatient_beds.release(bed_request)

    def patient(info):

        yield env.timeout(info["arrival"])
        arrival_time = env.now

        # Wait for an ER treatment space
        with er_spaces.request() as space_request:
            yield space_request

            space_waits.append(env.now - arrival_time)

            # Wait for a doctor
            doctor_start = env.now

            with doctors.request() as doctor_request:
                yield doctor_request

                doctor_waits.append(env.now - doctor_start)

                yield env.timeout(info["doctor_time"])

            # Determine whether inpatient admission is needed
            if info["needs_admission"]:

                boarding_start = env.now

                bed_request = inpatient_beds.request()
                yield bed_request

                boarding_times.append(env.now - boarding_start)

                env.process(
                    inpatient_care(
                        info["inpatient_stay"],
                        bed_request
                    )
                )

            # Record total time spent in the ER
            er_times.append(env.now - arrival_time)

    for info in patients:
        env.process(patient(info))

    env.run()

    return {
        "Patients processed": len(er_times),
        "Average ER time": np.mean(er_times),
        "Average boarding time": (
            np.mean(boarding_times) if boarding_times else 0
        ),
        "Average doctor wait": np.mean(doctor_waits),
        "Average treatment space wait": np.mean(space_waits)
    }


def generate_configurations(
    base_doctors,
    base_beds,
    base_spaces,
    budget,
    doctor_cost=1000,
    bed_cost=500,
    space_cost=750
):

    configurations = []

    for extra_doctors, extra_beds, extra_spaces in product(
        range(0, 5),
        range(0, 51, 5),
        range(0, 16, 5)
    ):

        total_cost = (
            extra_doctors * doctor_cost
            + extra_beds * bed_cost
            + extra_spaces * space_cost
        )

        if total_cost <= budget:

            configurations.append({
                "Doctors": base_doctors + extra_doctors,
                "Inpatient beds": base_beds + extra_beds,
                "ER spaces": base_spaces + extra_spaces,
                "Additional cost": total_cost
            })

    return pd.DataFrame(configurations)


def optimize_resources(configurations, patients):

    optimization_results = []

    for config in configurations.to_dict("records"):

        results = simulate_hospital(
            patients=patients,
            doctor_count=int(config["Doctors"]),
            bed_count=int(config["Inpatient beds"]),
            er_capacity=int(config["ER spaces"])
        )

        optimization_results.append({
            **config,
            **results
        })

    results_df = pd.DataFrame(optimization_results)

    # Rank configurations by ER time, then cost
    results_df = results_df.sort_values(
        ["Average ER time", "Additional cost"]
    ).reset_index(drop=True)

    return results_df


def evaluate_configurations(
    forecast,
    configurations,
    admission_rate=0.15,
    average_stay_hours=48,
    average_doctor_minutes=15,
    demand_multipliers=(1.0,),
    seeds=(42, 100, 200)
):
    all_results = []

    for multiplier in demand_multipliers:

        adjusted = forecast.copy()

        adjusted["Predicted arrivals"] = np.rint(
            adjusted["Predicted arrivals"] * multiplier
        ).astype(int)

        for seed in seeds:

            patients = generate_custom_patients(
                adjusted,
                admission_rate=admission_rate,
                average_stay_hours=average_stay_hours,
                average_doctor_minutes=average_doctor_minutes,
                seed=seed
            )

            results = optimize_resources(
                configurations, patients
            )

            results["Demand multiplier"] = multiplier
            results["Seed"] = seed

            all_results.append(results)

    return pd.concat(all_results, ignore_index=True)


def rank_configurations(results, mode="standard"):

    if mode not in ("standard", "uncertainty-aware"):
        raise ValueError("Invalid optimization mode")

    columns = [
        "Doctors",
        "Inpatient beds",
        "ER spaces",
        "Additional cost"
    ]

    scenario_summary = results.groupby(
        columns + ["Demand multiplier"],
        as_index=False
    )["Average ER time"].mean()

    ranked = scenario_summary.groupby(
        columns,
        as_index=False
    ).agg(
        **{
            "Mean ER time": ("Average ER time", "mean"),
            "Worst scenario ER time": ("Average ER time", "max")
        }
    )

    expected = scenario_summary[
        scenario_summary["Demand multiplier"] == 1.0
    ][columns + ["Average ER time"]].rename(
        columns={"Average ER time": "Expected ER time"}
    )

    ranked = ranked.merge(expected, on=columns)

    if mode == "uncertainty-aware":
        sort_columns = [
            "Worst scenario ER time",
            "Mean ER time",
            "Additional cost"
        ]
    else:
        sort_columns = [
            "Expected ER time",
            "Additional cost"
        ]

    return ranked.sort_values(
        sort_columns
    ).reset_index(drop=True)


def train_forecaster(data_path=DATA):
    """Evaluate with a chronological split, then train on all available data."""
    history = pd.read_csv(data_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    X = create_features(history["Date"])
    y = history["patient_arrivals"]
    split = int(len(X) * .8)
    baseline = DummyRegressor(strategy="mean").fit(X.iloc[:split], y.iloc[:split])
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42)
    model.fit(X.iloc[:split], y.iloc[:split])
    actual = y.iloc[split:]
    baseline_pred = baseline.predict(X.iloc[split:])
    forest_pred = model.predict(X.iloc[split:])
    baseline_mae = mean_absolute_error(actual, baseline_pred)
    forest_mae = mean_absolute_error(actual, forest_pred)
    heldout = pd.DataFrame({
        "Date": history["Date"].iloc[split:].to_numpy(),
        "Actual": actual.to_numpy(),
        "Random Forest": forest_pred,
        "Historical average": baseline_pred
    })
    model.fit(X, y)
    return model, {
        "records": len(history), "train": split, "test": len(history)-split,
        "baseline_mae": baseline_mae, "forest_mae": forest_mae,
        "improvement": (baseline_mae-forest_mae)/baseline_mae*100,
        "heldout": heldout
    }


def predict_patient_demand(model, start_date, days=7):
    dates = pd.date_range(start=start_date, periods=days, freq="D")
    return pd.DataFrame({
        "Date": dates,
        "Predicted arrivals": np.rint(model.predict(create_features(dates))).astype(int)
    })


def run_flowiq(model, start_date, days=7, base_doctors=4, base_beds=30,
               base_spaces=15, budget=15000, doctor_cost=1000, bed_cost=500,
               space_cost=750, admission_rate=.15, average_stay_hours=48,
               average_doctor_minutes=15, mode="uncertainty-aware",
               seeds=(42, 100, 200), progress=None):
    """Run the original notebook's exhaustive search and ranking.
    Optional progress callback receives a completed fraction and message.
    """
    if mode not in ("standard", "uncertainty-aware"):
        raise ValueError("Invalid optimization mode")
    if days < 1 or min(base_doctors, base_beds, base_spaces) < 1:
        raise ValueError("Days and capacities must be positive")
    if budget < 0 or min(doctor_cost, bed_cost, space_cost) <= 0:
        raise ValueError("Invalid budget or resource costs")
    if not 0 <= admission_rate <= 1 or min(average_stay_hours, average_doctor_minutes) <= 0:
        raise ValueError("Invalid patient assumptions")
    if not seeds:
        raise ValueError("At least one random seed is required")
    forecast = predict_patient_demand(model, start_date, days)
    configurations = generate_configurations(base_doctors, base_beds, base_spaces,
                                             budget, doctor_cost, bed_cost, space_cost)
    multipliers = (1.0, 1.1, 1.2) if mode == "uncertainty-aware" else (1.0,)
    parts = []
    total = len(multipliers)*len(seeds)
    for multiplier in multipliers:
        adjusted = forecast.copy()
        adjusted["Predicted arrivals"] = np.rint(adjusted["Predicted arrivals"]*multiplier).astype(int)
        for seed in seeds:
            patients = generate_custom_patients(adjusted, admission_rate, average_stay_hours,
                                                average_doctor_minutes, seed)
            result = optimize_resources(configurations, patients)
            if not (result["Patients processed"] == len(patients)).all():
                raise RuntimeError("Simulation did not process all arrivals")
            result["Demand multiplier"] = multiplier
            result["Seed"] = seed
            parts.append(result)
            if progress:
                progress(len(parts)/total, f"Completed {len(parts)} of {total} demand/seed batches")
    results = pd.concat(parts, ignore_index=True)
    ranked = rank_configurations(results, mode)
    baseline = ranked[ranked["Additional cost"] == 0].iloc[0]
    best = ranked.iloc[0]
    reduction = 100*(baseline["Expected ER time"]-best["Expected ER time"])/baseline["Expected ER time"]
    return {"forecast": forecast, "configurations": configurations,
            "simulation_results": results, "ranked": ranked, "baseline": baseline.to_dict(),
            "best_configuration": best.to_dict(), "expected_reduction": reduction,
            "mode": mode}
