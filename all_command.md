# YEScale Full Pipeline Commands

## 0. Di vao repo

```bash
cd /home/tungnvt5re/Downloads/kiwi_momo/oran-rag-qwen3/cm/archive/tungnvt5_node3/oran_rag/oran-rag-qwen3
```

## 1. Tao moi truong Python

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

## 2. Nap config env cho YEScale

File env da tao san:

```text
.env.yescale
```

Nap env vao shell hien tai:

```bash
unset YESCALE_MODEL
unset YESCALE_BASE_URL
unset YESCALE_API_KEY
set -a
source .env.yescale
set +a
```

Kiem tra:

```bash
echo "$YESCALE_BASE_URL"
echo "$YESCALE_MODEL"
echo "$YESCALE_API_KEY" | sed 's/./*/g'
```

Neu muon doi model, sua dong `YESCALE_MODEL=...` trong `.env.yescale`, roi `source` lai file env.

Config se dung file:

```text
configs/app_yescale.yaml
```

## 3. Them PDF raw moi

Neu repo nay duoc clone bang Git LFS, hay keo object that truoc:

```bash
git lfs pull
```

Refresh lai `data/raw_specs/` bang cac PDF that tu `data/full_oran_specs/`:

```bash
mkdir -p data/raw_specs
cp -f data/full_oran_specs/*.pdf data/raw_specs/
```

Copy them cac file PDF spec vao:

```bash
cp /duong/dan/toi/spec_1.pdf data/raw_specs/
cp /duong/dan/toi/spec_2.pdf data/raw_specs/
```

Dem so file PDF hien co:

```bash
find data/raw_specs -maxdepth 1 -type f -name '*.pdf' | wc -l
```

## 4. Build corpus

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

PYTHONPATH=src python -m oran_rag.ingest.build_corpus \
  --config configs/app_yescale.yaml \
  --reset_docstore
```

Kiem tra output:

```bash
wc -l data/intermediate/chunks.jsonl
ls -lh data/indexes/docstore.sqlite
```

## 5. Build indexes

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

PYTHONPATH=src python -m oran_rag.index.bm25_index build \
  --config configs/app_yescale.yaml

PYTHONPATH=src python -m oran_rag.index.dense_index build \
  --config configs/app_yescale.yaml
```

Kiem tra output:

```bash
find data/indexes -maxdepth 2 -type f | sort
```

## 6. Test goi YEScale truc tiep

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

curl -s "$YESCALE_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $YESCALE_API_KEY" \
  -d "{
    \"model\": \"$YESCALE_MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Say hi in one short sentence.\"}],
    \"max_tokens\": 32,
    \"temperature\": 0
  }" | jq .
```

Neu ban muon test model co dinh, bo qua env va goi truc tiep:

```bash
curl -s "https://api.yescale.io/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $YESCALE_API_KEY" \
  -d '{
    "model": "claude-3-5-sonnet-20240620",
    "messages": [{"role": "user", "content": "Say hi in one short sentence."}],
    "max_tokens": 32,
    "temperature": 0
  }' | jq .
```

## 7. Chay API server cua project

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

PYTHONPATH=src python -m oran_rag.api.server \
  --config configs/app_yescale.yaml
```

Tab khac de test:

```bash
curl -s http://localhost:8000/health | jq .
```

```bash
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Which O-RAN Working Group focuses on the architecture description of Open Radio Access Networks?",
    "top_k": 10
  }' | jq .
```

## 8. Smoke test eval 10 cau

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

OUT_DIR="data/reports/eval_yescale_smoke_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app_yescale.yaml \
  --eval data/benchmarks/oranbench/fin_E_10.jsonl \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

Xem ket qua smoke test:

```bash
cat "$OUT_DIR/single.summary.json" | jq .
```

```bash
jq -c '{question, gold, pred_num, acc, citations_count}' "$OUT_DIR"/*.jsonl | head -20
```

## 9. Chay full pipeline eval E,M,H

Khuyen nghi chay single-process truoc khi tinh den multi-worker, vi benchmark lon va API co the bi rate limit.

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

OUT_DIR="data/reports/eval_yescale_full_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app_yescale.yaml \
  --bench_dir data/benchmarks/oranbench \
  --splits E,M,H \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

## 10. Neu muon shard song song theo GPU

Chi dung khi may co GPU va ban chap nhan nhieu worker goi YEScale song song:

```bash
source .venv/bin/activate
set -a
source .env.yescale
set +a

OUT_DIR="data/reports/eval_yescale_full_mgpu_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app_yescale.yaml \
  --bench_dir data/benchmarks/oranbench \
  --splits E,M,H \
  --gpus 0,1,2,3 \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

## 11. Xem ket qua sau full eval

Neu run single-process:

```bash
cat "$OUT_DIR/single.summary.json" | jq .
```

Neu run multi-worker:

```bash
cat "$OUT_DIR/aggregate.summary.json" | jq .
```

Dung script co san:

```bash
./VIEW_RESULTS.sh "$OUT_DIR"
```

Xem cac cau sai:

```bash
jq -c 'select(.question != null and .acc==0) | {question, gold, pred_num}' "$OUT_DIR"/*.jsonl | head -20
```

Xem retrieval debug:

```bash
jq -c 'select(.question != null) | {question, debug: ._debug}' "$OUT_DIR"/*.jsonl | head -5
```

## 12. Lenh full pipeline gon nhat

```bash
cd /home/tungnvt5re/Downloads/kiwi_momo/oran-rag-qwen3/cm/archive/tungnvt5_node3/oran_rag/oran-rag-qwen3
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
git lfs pull
mkdir -p data/raw_specs
cp -f data/full_oran_specs/*.pdf data/raw_specs/
set -a
source .env.yescale
set +a
PYTHONPATH=src python -m oran_rag.ingest.build_corpus \
  --config configs/app_yescale.yaml \
  --reset_docstore
PYTHONPATH=src python -m oran_rag.index.bm25_index build --config configs/app_yescale.yaml
PYTHONPATH=src python -m oran_rag.index.dense_index build --config configs/app_yescale.yaml
OUT_DIR="data/reports/eval_yescale_full_$(date +%Y%m%d_%H%M%S)"
PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app_yescale.yaml \
  --bench_dir data/benchmarks/oranbench \
  --splits E,M,H \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
./VIEW_RESULTS.sh "$OUT_DIR"
```

## 13. File lien quan

```text
.env.yescale
configs/app_yescale.yaml
all_command.md
```
