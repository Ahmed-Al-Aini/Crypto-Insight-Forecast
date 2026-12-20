# Dashboard implementation notes

- This is the first-page UI prototype for Crypto Insight Forecast.
- All visible market values are sourced from backend function results; missing data is shown as an em dash or empty state.
- Update the function signatures in `services/application_service.py` to match the final contracts agreed with the team.
- The navigation control is a visual scaffold for the app's sections. Each section can be connected to its dedicated page module in the next implementation phase.
- Install and run:
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
  ```
