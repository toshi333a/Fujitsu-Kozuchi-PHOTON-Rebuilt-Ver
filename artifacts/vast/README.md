# Vast Gate B bundle

- `adapter-icae-soft32-localmax.pt` — recommended (≈4.4×, digit_em≈0.875 on digit_v2)
- Code on branch `feat/photon-adapter-hpc-vast` (fact-biased identity residual)

## Reproduce (short digit_v2)

```bash
cd /workspace/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver
git pull origin feat/photon-adapter-hpc-vast
mkdir -p .photon models
cp artifacts/vast/adapter-icae-soft32-localmax.pt .photon/

PYTHONPATH=. python tests/adapter_bench.py \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-icae-soft32-localmax.pt \
  --validation data/digit_v2/val.jsonl --limit 16
```

## Length scale (digit_long)

```bash
# after git pull (includes data/digit_long)
PYTHONPATH=. python tests/adapter_bench.py \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-icae-soft32-localmax.pt \
  --validation data/digit_long/val.jsonl \
  --max-tokens 8192 --limit 12
```

Expect: digit_em stays high if fact-biased identity holds under buried long context.
