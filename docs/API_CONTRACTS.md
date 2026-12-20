# API Contracts

All contributors must keep function names and signatures stable after approval.
If a change is required, update this document and notify the integration owner.

| Owner | Module | Function | Input | Output |
|---|---|---|---|---|
| Data Engineer | `src.data.data_fetcher` | `fetch_market_data(symbol, period="1y")` | symbol, period | pandas DataFrame |
| Data Engineer | `src.data.data_cleaner` | `clean_market_data(data)` | DataFrame | cleaned DataFrame |
| Data Engineer | `src.data.database` | `save_market_data(data, destination=None)` | DataFrame, optional destination | documented storage result |
| Data Engineer | `src.data.database` | `load_market_data(symbol, start=None, end=None)` | query parameters | pandas DataFrame |
| Data Analyst | `src.analysis.technical_indicators` | `calculate_technical_indicators(data)` | DataFrame | DataFrame with agreed features |
| Data Analyst | `src.analysis.market_analysis` | `analyze_market(data)` | DataFrame | structured analysis result |
| Data Analyst | `src.analysis.clustering` | `cluster_market(data, n_clusters=3)` | DataFrame, cluster count | labels and metadata |
| ML Engineer | `src.machine_learning.preprocessing` | `prepare_training_data(data, target_column="close")` | DataFrame, target | X/y and documented split |
| ML Engineer | `src.machine_learning.model_trainer` | `train_models(X_train, y_train, config=None)` | training data | named model collection |
| ML Engineer | `src.machine_learning.model_evaluator` | `evaluate_models(models, X_test, y_test)` | models and test data | metrics table/dict |
| ML Engineer | `src.machine_learning.forecasting` | `forecast_prices(model, features, horizon=1)` | model, features, horizon | forecast result |

Every function must document exceptions, output schema, units, and a minimal example.
Do not return display-ready Streamlit objects from contributor modules.
