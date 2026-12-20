# Architecture

## Layers
- `src/data/`: market-data acquisition, cleaning, and persistence (Data Engineer).
- `src/analysis/`: indicators, market analysis, and clustering (Data Analyst).
- `src/machine_learning/`: preprocessing, training, evaluation, and forecasting (ML Engineer).
- `services/`: orchestration and integration checks (Integration/UI owner).
- `ui/` and `app.py`: Streamlit presentation only (Integration/UI owner).

## Dependency direction
`ui -> services -> src modules`

Contributor modules must not import Streamlit or implement UI pages.
The UI must not duplicate data science or model logic.
