#!/bin/bash
# Fetch the full Spider 2.0-DBT benchmark data (code + workspace seed DuckDBs
# + gold answers). Three sources are pulled in:
#
#  1. The xlang-ai/Spider2 GitHub repo (sparse-checkout of spider2-dbt/).
#     Provides: examples/spider2-dbt.jsonl, examples/<iid>/ task templates
#     (sans the heavy .duckdb seeds), evaluation_suite/ scorer + jsonl gold.
#
#  2. DBT_start_db.zip  (Google Drive, ~big) — workspace seed .duckdb files,
#     extracted INTO examples/<iid>/.
#
#  3. dbt_gold.zip      (Google Drive, ~big) — gold answer .duckdb files,
#     extracted INTO evaluation_suite/gold/<iid>/.
#
# After this script runs, the eval scorer (eval.sh) and reproduce.sh can both
# find everything they need under spider2_data/.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Commit used for the shipped submission. Update only if the upstream evaluator
# or task set change in a way you want to track.
SPIDER2_COMMIT="${SPIDER2_COMMIT:-01a4c67c1e3f6ab9032716b050a927abbb245f65}"

# Google Drive IDs are documented in upstream spider2-dbt/README.md.
DBT_START_DB_ID="${DBT_START_DB_ID:-1N3f7BSWC4foj-V-1C9n8M2XmgV7FOcqL}"
DBT_GOLD_ID="${DBT_GOLD_ID:-1s0USV_iQLo4oe05QqAMnhGGp5jeejCzp}"

if [ -d spider2_data ]; then
    echo "spider2_data/ already exists; remove it first if you want to refetch."
    exit 0
fi

if [ -z "$(command -v gdown)" ]; then
    echo "gdown is required to download from Google Drive." >&2
    echo "Install with: pip install gdown" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap "rm -rf $tmp" EXIT

# ---- 1. Clone the repo (sparse checkout of spider2-dbt/) ---------------------
git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/xlang-ai/Spider2 "$tmp/Spider2"
cd "$tmp/Spider2"
git sparse-checkout init --cone
git sparse-checkout set spider2-dbt
git checkout "$SPIDER2_COMMIT"
cd "$SCRIPT_DIR"

mkdir -p spider2_data
mv "$tmp/Spider2/spider2-dbt/examples"           spider2_data/examples
mv "$tmp/Spider2/spider2-dbt/evaluation_suite"   spider2_data/evaluation_suite
rm -rf spider2_data/evaluation_suite/__pycache__

# ---- 2. Download + extract DBT_start_db.zip (workspace seed DuckDBs) --------
# Upstream's setup.py extracts the zip into temp_spider2/<iid>/ and then walks
# it moving each .duckdb into examples/<iid>/. We inline that logic here.
gdown "https://drive.google.com/uc?id=$DBT_START_DB_ID" -O "$tmp/DBT_start_db.zip"
gdown "https://drive.google.com/uc?id=$DBT_GOLD_ID"     -O "$tmp/dbt_gold.zip"

mkdir -p "$tmp/extract_start" "$tmp/extract_gold"
python3 - "$tmp/DBT_start_db.zip" "$tmp/extract_start" "$SCRIPT_DIR/spider2_data/examples" <<'PY'
import os, shutil, sys, zipfile
zip_path, extract_dir, target_base = sys.argv[1:]
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(extract_dir)
for folder in os.listdir(extract_dir):
    folder_path = os.path.join(extract_dir, folder)
    if folder == "__MACOSX" or not os.path.isdir(folder_path):
        continue
    for root, _, files in os.walk(folder_path):
        for fn in files:
            if fn.endswith(".duckdb"):
                target_folder = os.path.join(target_base, folder)
                os.makedirs(target_folder, exist_ok=True)
                shutil.move(os.path.join(root, fn),
                            os.path.join(target_folder, fn))
PY

python3 - "$tmp/dbt_gold.zip" "$tmp/extract_gold" "$SCRIPT_DIR/spider2_data/evaluation_suite/gold" <<'PY'
import os, shutil, sys, zipfile
zip_path, extract_dir, target_base = sys.argv[1:]
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(extract_dir)
for folder in os.listdir(extract_dir):
    folder_path = os.path.join(extract_dir, folder)
    if folder == "__MACOSX" or not os.path.isdir(folder_path):
        continue
    for root, _, files in os.walk(folder_path):
        for fn in files:
            if fn.endswith(".duckdb"):
                target_folder = os.path.join(target_base, folder)
                os.makedirs(target_folder, exist_ok=True)
                shutil.move(os.path.join(root, fn),
                            os.path.join(target_folder, fn))
PY

# ---- 3. Patch eval_utils.py to not hard-require google-cloud-bigquery -------
# It's only used by the Lite/Snow tracks; we just want DBT eval to load.
python3 - <<'PY'
import re, pathlib
p = pathlib.Path('spider2_data/evaluation_suite/eval_utils.py')
src = p.read_text()
patched = re.sub(
    r'^from google\.cloud import bigquery\s*$',
    'try:\n    from google.cloud import bigquery\nexcept ImportError:\n    bigquery = None',
    src, count=1, flags=re.MULTILINE,
)
if patched == src:
    print('warning: eval_utils.py google.cloud import not found; skipped patch')
else:
    p.write_text(patched)
    print('patched: eval_utils.py google.cloud import is now optional')
PY

echo ""
echo "Done. Layout:"
echo "  spider2_data/examples/             ($(ls spider2_data/examples | wc -l) entries)"
echo "  spider2_data/examples/spider2-dbt.jsonl ($(grep -c instance_id spider2_data/examples/spider2-dbt.jsonl) tasks)"
echo "  spider2_data/evaluation_suite/     ($(ls spider2_data/evaluation_suite | wc -l) files)"
echo "  spider2_data/evaluation_suite/gold/ ($(ls spider2_data/evaluation_suite/gold | grep -v jsonl | wc -l) per-task dirs)"
