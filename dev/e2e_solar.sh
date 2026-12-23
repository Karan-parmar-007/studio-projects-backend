#!/usr/bin/env bash
# Local solar end-to-end. Exits on the first failure. Does not touch pm2 or production.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source dev/env.sh
PY="${SOLAR_PYTHON:-$HOME/models/solar/venv/bin/python}"
API="${SOLAR_API:-http://127.0.0.1:8009}"
LOG="${HOME}/models/solar/e2e.log"
mkdir -p "$(dirname "$LOG")"
exec > >(tee "$LOG") 2>&1

echo "== seed =="
"$PY" -m tools.solar.seed all
DEMO_ID="$("$PY" - <<'PY'
import asyncio, json
from sqlalchemy import text
from app.db.session import PostgresSession

async def main():
    pg = PostgresSession()
    async with pg.sessionmaker() as s:
        row = (await s.execute(text("SELECT id, status FROM studio.solar_missions WHERE kind='demo' ORDER BY created_at DESC LIMIT 1"))).mappings().first()
        print(row["id"])
    await pg.dispose()
asyncio.run(main())
PY
)"

echo "demo mission $DEMO_ID"
for i in $(seq 1 120); do
  BODY="$(curl -sf "$API/api/studio/solar/missions/$DEMO_ID")"
  STATUS="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['status'])" "$BODY")"
  echo "poll $i $STATUS"
  if [ "$STATUS" = "ready" ]; then
    break
  fi
  if [ "$STATUS" = "failed" ]; then
    echo "$BODY"
    exit 1
  fi
  sleep 5
done
test "$STATUS" = "ready"

echo "== evaluate =="
"$PY" -m tools.solar.evaluate --mission "$DEMO_ID" --truth "$HOME/models/solar/missions/full.truth.json"

echo "== media =="
FRAME_ID="$(curl -sf "$API/api/studio/solar/missions/$DEMO_ID/frames" | python3 -c "import json,sys; print(json.load(sys.stdin)['features'][0]['properties']['id'])")"
DEFECT_ID="$(curl -sf "$API/api/studio/solar/missions/$DEMO_ID/defects" | python3 -c "import json,sys; feats=json.load(sys.stdin)['features'];
print(feats[0]['properties']['id'] if feats else '')")"
for kind in rgb thermal fused; do
  code_type="$(curl -sf -D - -o /tmp/solar-$kind.bin "$API/api/studio/solar/media/$FRAME_ID/$kind" | tr -d '\r' | awk 'BEGIN{c="";t=""} /^HTTP/{c=$2} tolower($1)=="content-type:"{t=$2} END{print c,t}')"
  echo "$kind $code_type size=$(wc -c < /tmp/solar-$kind.bin)"
  test "$(wc -c < /tmp/solar-$kind.bin)" -gt 0
done
if [ -n "$DEFECT_ID" ]; then
  curl -sf -o /tmp/solar-crop.bin "$API/api/studio/solar/media/defects/$DEFECT_ID"
  test "$(wc -c < /tmp/solar-crop.bin)" -gt 0
fi

echo "== archive search =="
ARCHIVE_ID="$(curl -sf "$API/api/studio/solar/missions" | python3 -c "import json,sys; ms=json.load(sys.stdin); print(next(m['id'] for m in ms if m['kind']=='archive'))")"
SEARCH="$(curl -sf "$API/api/studio/solar/frames/search?mission_id=$ARCHIVE_ID&bbox=71.90,27.52,71.92,27.54")"
python3 -c "import json,sys; body=json.loads(sys.argv[1]); assert body['count']>0, body" "$SEARCH"
EXPLAIN="$(curl -sf "$API/api/studio/solar/frames/search/explain?mission_id=$ARCHIVE_ID&bbox=71.90,27.52,71.92,27.54")"
python3 -c "import json,sys; body=json.loads(sys.argv[1]); nodes=' '.join(body['indexed']['node_types']); assert 'Index' in nodes or 'Bitmap' in nodes, body" "$EXPLAIN"

echo "e2e core checks passed"
