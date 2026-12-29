"""Delete leftover Solar Inspection objects from Garage.

Safe to run more than once. Does nothing when Garage is not configured.
"""

from __future__ import annotations

import asyncio
import sys

from app.config import garage_settings
from app.db.garage import delete_prefix, garage_client

PREFIX = "studio/solar/"


async def drop() -> int:
    async with garage_client() as client:
        return await delete_prefix(client, PREFIX)


def main() -> None:
    if not garage_settings.configured:
        print("Garage is not configured; no solar objects to delete.", flush=True)
        return
    deleted = asyncio.run(drop())
    print(f"Deleted {deleted} Garage object(s) under {PREFIX}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"Could not delete solar Garage objects: {exc}", file=sys.stderr, flush=True)
        raise
