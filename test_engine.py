from engine import train_forecaster, predict_patient_demand, run_flowiq

if __name__ == "__main__":
    model, metrics = train_forecaster()
    assert metrics["records"] == 1096
    assert metrics["train"] == 876 and metrics["test"] == 220
    assert abs(metrics["baseline_mae"]-16.08)<.02
    assert abs(metrics["forest_mae"]-15.08)<.15 # minor library-version differences
    forecast = predict_patient_demand(model, "2027-01-01", 7)
    assert forecast["Predicted arrivals"].sum() > 0
    result = run_flowiq(model, "2027-01-01", days=1, budget=0, mode="standard", seeds=(42,))
    assert len(result["configurations"]) == 1
    assert len(result["simulation_results"]) == 1
    assert result["best_configuration"]["Additional cost"] == 0
    assert abs(result["expected_reduction"]) < 1e-9
    print("All FlowIQ smoke checks passed.")
