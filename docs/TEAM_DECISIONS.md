# Team Decisions

1. Contributors own only their assigned `src/` subfolders.
2. The integration/UI owner owns `app.py`, `ui/`, and `services/`.
3. No contributor may import Streamlit in `src/`.
4. Work in individual Git branches; merge to `main` only through reviewed pull requests.
5. Do not rename or remove contracted functions without approval.
6. Every function must include a docstring and unit tests.
7. Missing modules/functions must produce an explicit unavailable status; never fabricate outputs.
8. Agree on data schema and API contracts before parallel implementation.
