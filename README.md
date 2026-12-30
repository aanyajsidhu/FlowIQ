# FlowIQ — Hospital resource planning
Aanya Sidhu | TKS Healthcare AI Create

A Streamlit prototype that integrates the calendar-based Random Forest forecast, SimPy patient-flow model, budget-constrained search and uncertainty-aware ranking from the Create notebook. This is an educational tool, not a validated hospital planning system.

## Run
Install Python 3.11 or later, then from the folder containing app.py:
```sh
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Create a GitHub repository, upload the contents of this folder (including davis_arrivals.csv, app.py, engine.py and requirements.txt), then create a Streamlit Community Cloud app connected to the repository, with app.py as the entrypoint. Include the optional .streamlit/config.toml folder to retain the theme.

The original Colab notebook is preserved and is not required at runtime. The CSV includes only DAVIS daily aggregate arrival counts and dates. Streamlit trains the Random Forest on startup and caches it. No live patient information or credentials are required.

## Data and methodology
Source: https://github.com/forecastingEDs/Feature-engineering-and-machine-learning-algorithms — datasets.xlsx, Datasets sheet, 1,096 DAVIS records (2014–2016); only Date and attendences retained, with attendences renamed patient_arrivals.
Simulation inspiration: https://github.com/BeatriceBon/Patient-Flow-Modeling-in-Hospital-Emergency-Departments-with-DES.

The engine uses the same calendar feature definitions, Random Forest settings, patient generation, SimPy resource logic, configuration enumeration and ranking as the Create notebook. The forecast is calculated from a model retrained on historical data, not from a hardcoded demonstration result. Each analysis simulates new patient flows using the chosen settings and fixed seeds (42, 100, 200).
Costs are hypothetical budget units, not real expenditures. Default dates illustrate extrapolation from old data, not verified forecasts.

## Smoke test
```sh
python test_engine.py
```
