# Data Schema

Agree and record the canonical schema before implementation.

Recommended baseline:
- `timestamp`: timezone-aware datetime index or column; choose one convention.
- `open`, `high`, `low`, `close`: numeric prices.
- `volume`: numeric volume.
- `symbol`: market symbol when multiple assets are stored.

Document currency, exchange/provider, missing-value policy, duplicate handling,
frequency, timezone, and units. Do not silently mix sources or timezones.
