"""Write the API's OpenAPI spec to a file (the frontend generates its types from it).

    python scripts/export_openapi.py web/openapi.json
"""
import json
import sys

from indian_portfolio_agent.api.app import app

out = sys.argv[1] if len(sys.argv) > 1 else "openapi.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(app.openapi(), f, indent=2)
print(f"wrote {out}")
