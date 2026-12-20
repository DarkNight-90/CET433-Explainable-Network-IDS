"""Persist inference and explanation output-space metadata additively."""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from alembic import op

revision = "b0809_0003"
down_revision = "b0407_0002"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("predictions", sa.Column("inference_details", JSONB, server_default="{}", nullable=False))
    op.add_column("explanations", sa.Column("attribution_details", JSONB, server_default="{}", nullable=False))


def downgrade():
    op.execute("""DO $$ BEGIN IF EXISTS
      (SELECT 1 FROM predictions WHERE inference_details <> '{}'::jsonb) OR EXISTS
      (SELECT 1 FROM explanations WHERE attribution_details <> '{}'::jsonb)
      THEN RAISE EXCEPTION 'Inference provenance must be preserved'; END IF; END $$""")
    op.drop_column("explanations", "attribution_details")
    op.drop_column("predictions", "inference_details")
