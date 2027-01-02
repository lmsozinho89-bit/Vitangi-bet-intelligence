#!/usr/bin/env python3
"""Validate the bundled VITANGI fixture snapshot without network access."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from provider_contract import validate_snapshot


def main() -> int:
    snapshot_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/fixtures.json")
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "valid": False,
            "snapshot": str(snapshot_path),
            "error": f"{type(exc).__name__}: {exc}",
        }, indent=2), file=sys.stderr)
        return 2

    fixtures = payload.get("fixtures") if isinstance(payload, dict) else payload
    try:
        report = validate_snapshot(fixtures)
    except ValueError as exc:
        print(json.dumps({
            "valid": False,
            "snapshot": str(snapshot_path),
            "error": str(exc),
        }, indent=2), file=sys.stderr)
        return 2

    report["snapshot"] = str(snapshot_path)
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
