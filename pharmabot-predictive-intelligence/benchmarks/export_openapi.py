"""Writes docs/openapi.json from the code; the platform does not have to run."""

import json
from pathlib import Path

from pharmabot_api.main import app

if __name__ == "__main__":
    file = Path(__file__).resolve().parent.parent / "docs/openapi.json"
    file.write_text(json.dumps(app.openapi(), indent=1) + "\n")
    print(f"{len(app.openapi()['paths'])} paths")
