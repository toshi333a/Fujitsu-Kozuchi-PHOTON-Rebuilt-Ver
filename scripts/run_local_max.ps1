# Local-max PHOTON-Adapter recipe (Gate A+): fact-biased identity residual.
# Requires: models/qwen2.5-0.5b-instruct-fp16.gguf, data/digit_v2/{train,val}.jsonl
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = $Root
$Gguf = "models/qwen2.5-0.5b-instruct-fp16.gguf"
$Val = "data/digit_v2/val.jsonl"
$Train = "data/digit_v2/train.jsonl"

Write-Host "== soft32 train (≈4x) =="
py -3.12 -m photon_adapter.train_icae `
  --train $Train --validation $Val --gguf $Gguf `
  --output .photon/adapter-icae-soft32-localmax.pt `
  --soft-tokens 32 --identity-logit 8 `
  --ae-steps 60 --qa-steps 160 --lr 1e-4 `
  --qa-weight 2.0 --digit-oversample 2 `
  --select-by greedy_fact --greedy-limit 12 --log-every 20

Write-Host "== bench soft32 =="
py -3.12 tests/adapter_bench.py `
  --gguf $Gguf --adapter .photon/adapter-icae-soft32-localmax.pt `
  --validation $Val --limit 16 `
  --output .photon/bench-soft32-localmax-digit_v2.json

Write-Host "== soft128 localmax (identity_logit=8 on Gate A ckpt) =="
py -3.12 -c @"
import torch
src=torch.load('.photon/adapter-icae-soft128-gateA-pass.pt', map_location='cpu', weights_only=False)
src['identity_logit']=torch.tensor(8.0)
src['config']=dict(src.get('config') or {})
src['config']['identity_gate']=float(torch.sigmoid(src['identity_logit']).item())
src['config']['fact_biased_identity']=True
torch.save(src, '.photon/adapter-icae-soft128-localmax.pt')
print('ok', src['config']['identity_gate'])
"@

py -3.12 tests/adapter_bench.py `
  --gguf $Gguf --adapter .photon/adapter-icae-soft128-localmax.pt `
  --validation $Val --limit 16 `
  --output .photon/bench-soft128-localmax-digit_v2.json

Write-Host "Done. See .photon/bench-*-localmax-digit_v2.json"
