"""Drop Solar Inspection tables. PostGIS and schema gis stay.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-29

0007 stays in the history because production already applied it. This revision
removes the five solar tables only. The shared Postgres image keeps PostGIS.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0008"
down_revision: Union[str, None] = "0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "studio"


def upgrade() -> None:
    for table in (
        "solar_defects",
        "solar_frames",
        "solar_missions",
        "solar_modules",
        "solar_sites",
    ):
        op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.{table}")


def downgrade() -> None:
    # Recreating the solar schema is 0007's upgrade. This downgrade is a no-op
    # so a rollback does not invent empty tables the app no longer uses.
    pass
