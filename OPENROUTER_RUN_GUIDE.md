# Huong dan chay project voi OpenRouter

File nay mo ta cach chay project tu dau theo huong:

- them PDF spec O-RAN moi vao `data/raw_specs/`
- build corpus
- build index
- chay API server de hoi dap
- chay eval tren benchmark
- xem ket qua

Huong dan nay uu tien dung `OpenRouter` lam LLM backend, khong can chay local LLM hay vLLM.

## 1. Trang thai hien tai cua repo

Hien tai repo da co cau hinh de chay qua OpenRouter:

- file config chinh: `configs/app.yaml`
- backend: `model.backend: openrouter`
- base URL: `https://openrouter.ai/api/v1`
- API key doc tu bien moi truong `OPENROUTER_API_KEY`

Toi da sua lai phan tich hop de:

- backend `openrouter` duoc code nhan dien chinh thuc
- API key doc tu environment, khong hard-code trong config
- neu co `OPENROUTER_REFERER` va `OPENROUTER_TITLE` thi request se gui kem header phu hop cho OpenRouter
- reranker tu dong chon CUDA neu co GPU, nguoc lai chay CPU

Luu y:

- `QUICK_START.sh` hien nghieng ve kieu chay local/multi-GPU. Neu muc tieu cua ban la chay qua OpenRouter thi nen lam theo guide nay.
- Build index van co the tan dung GPU neu may co GPU, nhung LLM thi se goi ra ngoai qua OpenRouter.

## 2. Kich thuoc benchmark trong repo

Benchmark trong `data/benchmarks/oranbench/` hien co:

- `fin_E_10.jsonl`: 10 cau
- `fin_E.json`: 1,139 cau
- `fin_M.json`: 9,570 cau
- `fin_H.json`: 3,243 cau

Tong full benchmark E+M+H la 13,952 cau. Chay full qua OpenRouter co the ton nhieu thoi gian va chi phi. Nen test nho truoc, sau do moi chay full.

## 3. Chuan bi moi truong

Di chuyen vao root project:

```bash
cd /home/tungnvt5re/Downloads/kiwi_momo/oran-rag-qwen3/cm/archive/tungnvt5_node3/oran_rag/oran-rag-qwen3
```

Tao virtualenv va cai dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

Neu muon kiem tra nhanh:

```bash
python -c "import torch; print('torch', torch.__version__, 'cuda=', torch.cuda.is_available())"
python -c "import faiss, requests, yaml; print('basic deps ok')"
```

## 4. Set bien moi truong cho OpenRouter

Bat buoc:

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

Khuyen nghi:

```bash
export OPENROUTER_REFERER="https://your-project-or-company.example"
export OPENROUTER_TITLE="oran-rag-qwen3"
```

Kiem tra:

```bash
echo "$OPENROUTER_API_KEY" | sed 's/./*/g'
```

Neu ban mo shell moi, nho `source .venv/bin/activate` va export lai cac env var tren.

## 5. Chon model OpenRouter

Config hien tai trong `configs/app.yaml` dang de:

```yaml
model:
  backend: openrouter
  name: qwen/qwen3-4b:free
```

Neu muon doi model, sua truong `model.name` trong `configs/app.yaml`.

Vi model ID tren OpenRouter co the thay doi theo thoi diem va tai khoan, neu model hien tai khong ton tai thi vao dashboard/OpenRouter model list cua ban va thay lai `name` bang model ID dung.

## 6. Them PDF raw moi

Tat ca PDF input dat trong:

```text
data/raw_specs/
```

Repo hien tai dang co 92 file PDF trong folder nay.

Neu ban co them spec raw moi:

```bash
cp /duong/dan/toi/spec_moi_1.pdf data/raw_specs/
cp /duong/dan/toi/spec_moi_2.pdf data/raw_specs/
```

Kiem tra:

```bash
find data/raw_specs -maxdepth 1 -type f -name '*.pdf' | wc -l
```

Luu y:

- file phai la PDF text-selectable; neu la scan/OCR kem thi quality chunking va retrieval se giam
- sau khi them PDF moi, ban phai build lai corpus va index

## 7. Build corpus

Lenh:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m oran_rag.ingest.build_corpus --config configs/app.yaml
```

Script helper tuong duong:

```bash
bash scripts/01_build_corpus.sh
```

Output chinh:

- `data/intermediate/chunks.jsonl`
- `data/indexes/docstore.sqlite`

Khi xong, ban co the check:

```bash
wc -l data/intermediate/chunks.jsonl
ls -lh data/indexes/docstore.sqlite
```

## 8. Build index

Lenh:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m oran_rag.index.bm25_index build --config configs/app.yaml
PYTHONPATH=src python -m oran_rag.index.dense_index build --config configs/app.yaml
```

Script helper tuong duong:

```bash
bash scripts/02_build_index.sh
```

Output chinh:

- `data/indexes/bm25/bm25.pkl`
- `data/indexes/faiss/faiss.index`
- `data/indexes/faiss/meta.pkl`

Neu may khong co GPU, buoc dense index van co the chay CPU nhung se cham hon.

## 9. Smoke test bang API server

Buoc nay nen chay truoc khi eval benchmark de chac rang retrieval + OpenRouter dang thong.

Chay server:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m oran_rag.api.server --config configs/app.yaml
```

Hoac:

```bash
bash scripts/03_run_server_local.sh
```

Mo tab shell khac, goi thu:

```bash
curl -s http://localhost:8000/health | jq .
```

Hoi thu 1 cau:

```bash
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Which O-RAN Working Group focuses on the architecture description of Open Radio Access Networks?",
    "top_k": 10
  }' | jq .
```

Neu ra JSON co `answer` va `citations` la luong co ban da thong.

## 10. Chay eval nho truoc

Nen bat dau bang tap 10 cau:

```bash
source .venv/bin/activate
OUT_DIR="data/reports/eval_openrouter_smoke_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app.yaml \
  --eval data/benchmarks/oranbench/fin_E_10.jsonl \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

Kiem tra ket qua:

```bash
cat "$OUT_DIR/single.summary.json" | jq .
head -20 "$OUT_DIR/single.jsonl"
```

Neu smoke test nay chay tot moi nen len benchmark lon hon.

## 11. Chay eval tren benchmark

### 11.1. Chay 1 split truoc

Day la cach an toan nhat de uoc luong toc do va chi phi:

```bash
source .venv/bin/activate
OUT_DIR="data/reports/eval_openrouter_E_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app.yaml \
  --eval data/benchmarks/oranbench/fin_E.json \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

### 11.2. Chay full benchmark E,M,H theo single-process

Khuyen dung lenh nay neu ban chua chac ve toc do/rate-limit cua OpenRouter:

```bash
source .venv/bin/activate
OUT_DIR="data/reports/eval_openrouter_full_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app.yaml \
  --bench_dir data/benchmarks/oranbench \
  --splits E,M,H \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

### 11.3. Chay shard song song voi `--gpus`

Chi nen dung cach nay neu:

- may cua ban co GPU
- ban muon reranker chay nhanh hon
- ban muon spawn nhieu worker song song de tang throughput goi OpenRouter

Vi moi worker se tai index + reranker rieng, cach nay ton tai nguyen hon.

Vi du 4 worker:

```bash
source .venv/bin/activate
OUT_DIR="data/reports/eval_openrouter_full_mgpu_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app.yaml \
  --bench_dir data/benchmarks/oranbench \
  --splits E,M,H \
  --gpus 0,1,2,3 \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0
```

Neu ban chay OpenRouter nhung may khong co GPU thi bo han `--gpus`.

## 12. Xem ket qua sau eval

Repo da co script xem ket qua:

```bash
./VIEW_RESULTS.sh "$OUT_DIR"
```

Hoac doc truc tiep:

```bash
cat "$OUT_DIR/aggregate.summary.json" | jq .
```

Neu la run single-process:

```bash
cat "$OUT_DIR/single.summary.json" | jq .
```

Xem 1 it du doan:

```bash
jq -c '{question, gold, pred_num, acc, citations_count}' "$OUT_DIR"/*.jsonl | head -20
```

Xem cac cau sai:

```bash
jq -c 'select(.question != null and .acc==0) | {question, gold, pred_num}' "$OUT_DIR"/*.jsonl | head -20
```

Xem retrieval debug:

```bash
jq -c 'select(.question != null) | {question, debug: ._debug}' "$OUT_DIR"/*.jsonl | head -5
```

Neu la run multi-worker, file tong hop chinh la:

- `aggregate.summary.json`
- `EXPERIMENT_REPORT.md`
- `all_workers.log.txt`

## 13. Khi ban them PDF moi sau nay

Moi lan them, xoa, doi ten, hoac thay doi tap PDF trong `data/raw_specs/`, lam lai theo thu tu:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m oran_rag.ingest.build_corpus --config configs/app.yaml
PYTHONPATH=src python -m oran_rag.index.bm25_index build --config configs/app.yaml
PYTHONPATH=src python -m oran_rag.index.dense_index build --config configs/app.yaml
```

Sau do:

- restart API server neu dang chay
- hoac chay lai eval

Khong can dong vao benchmark; benchmark nam san trong `data/benchmarks/oranbench/`.

## 14. Thu muc output quan trong

Input:

- `data/raw_specs/`: PDF raw cua ban
- `data/benchmarks/oranbench/`: benchmark

Artifacts sau ingest/index:

- `data/intermediate/chunks.jsonl`
- `data/indexes/docstore.sqlite`
- `data/indexes/bm25/bm25.pkl`
- `data/indexes/faiss/faiss.index`
- `data/indexes/faiss/meta.pkl`

Artifacts sau eval:

- `data/reports/.../single.summary.json`
- `data/reports/.../aggregate.summary.json`
- `data/reports/.../*.jsonl`
- `data/reports/.../*.csv`
- `data/reports/.../EXPERIMENT_REPORT.md`

## 15. Loi thuong gap

### 15.1. Loi 401/403 tu OpenRouter

Kiem tra:

```bash
echo "$OPENROUTER_API_KEY"
```

Va test thang API:

```bash
curl -X POST https://openrouter.ai/api/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  -d '{
    "model": "qwen/qwen3-4b:free",
    "messages": [{"role": "user", "content": "Say hi"}]
  }'
```

### 15.2. Loi model khong ton tai

Sua `model.name` trong `configs/app.yaml` thanh model ID dung tren OpenRouter ma tai khoan cua ban dang co.

### 15.3. Khong co GPU

Van chay duoc.

- OpenRouter khong can GPU cho LLM
- dense index va reranker se chay CPU
- toc do se cham hon

### 15.4. Eval full qua cham

Day la binh thuong vi benchmark full rat lon. Cach lam hop ly:

1. chay `fin_E_10.jsonl`
2. chay `fin_E.json`
3. chi sau do moi chay `E,M,H`

### 15.5. PDF extract text xau

Neu PDF scan/OCR kem, chunking va retrieval se xau. Thu dung ban PDF text-selectable tot hon.

## 16. Lenh toi khuyen dung nhat

Neu chi muon chay dung tu dau toi benchmark voi OpenRouter, day la thu tu toi khuyen dung:

```bash
cd /home/tungnvt5re/Downloads/kiwi_momo/oran-rag-qwen3/cm/archive/tungnvt5_node3/oran_rag/oran-rag-qwen3
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt

export OPENROUTER_API_KEY="your-openrouter-api-key"
export OPENROUTER_REFERER="https://your-project-or-company.example"
export OPENROUTER_TITLE="oran-rag-qwen3"

PYTHONPATH=src python -m oran_rag.ingest.build_corpus --config configs/app.yaml
PYTHONPATH=src python -m oran_rag.index.bm25_index build --config configs/app.yaml
PYTHONPATH=src python -m oran_rag.index.dense_index build --config configs/app.yaml

OUT_DIR="data/reports/eval_openrouter_smoke_$(date +%Y%m%d_%H%M%S)"
PYTHONPATH=src python -m oran_rag.eval.run_eval \
  --config configs/app.yaml \
  --eval data/benchmarks/oranbench/fin_E_10.jsonl \
  --top_k 10 \
  --out_dir "$OUT_DIR" \
  --log_raw 1 \
  --log_prompt 0

./VIEW_RESULTS.sh "$OUT_DIR"
```

Sau khi smoke test on, doi `--eval data/benchmarks/oranbench/fin_E_10.jsonl` thanh:

```bash
--bench_dir data/benchmarks/oranbench --splits E,M,H
```

de chay benchmark day du.
