#!/usr/bin/env bash
# RL job (one 80 GB GPU, image vllm/vllm-openai:v0.30.0): SFT re-creation -> step-0 evals -> pass@8 pre-pass ->
# GRPO with reward v2 under a wall-clock budget -> final evals -> pre-registered G3 -> payload in the log.
# Gates (docs/RL_ENVIRONMENT.md): G0 toolchain smoke (vLLM save path + TRL colocate) before paying for SFT;
# G1 signal (in-band prompts + RL-val headroom) before GRPO; budget deadline; G3 adoption (one-sided McNemar).
# Fallbacks: G0 TRL-colocate failure or G1 NO-GO -> RFT arm; vLLM failure -> SFT re-creation + HF evals only.
# Never place API keys on this host. DEADLINE_EPOCH / HOURLY_USD come from scripts/cloud/vast_run.py.
set -uo pipefail
T0=$(date +%s)
# absolute deadline set by the launcher at instance creation (image pull / boot time is already counted)
if [ -n "${DEADLINE_EPOCH:-}" ]; then END=$DEADLINE_EPOCH
else END=$(python3 -c "print(int($T0 + (float('${MAX_HOURS_F:-4.5}') - 0.4) * 3600))"); echo "WARNING: DEADLINE_EPOCH not set"; fi
left() { echo $(( END - $(date +%s) )); }
log() { echo "[finqa-rl $(date -u +%H:%M:%S) +$(( ($(date +%s) - T0) / 60 ))m \$$(python3 -c "print(round(($(date +%s)-$T0)/3600*float('${HOURLY_USD:-0}'),2))")] $*"; }
fatal() { log "FATAL $*"; payload; log "FINQA_JOB_DONE"; sleep 1800; kill -TERM 1; exit 1; }
cd /workspace/repo/finqa-specialist || { log "FATAL no code"; kill -TERM 1; exit 1; }
# the vLLM image is built with uv: make sure `python` and a pip front-end exist
command -v python >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python
if python3 -m pip --version >/dev/null 2>&1; then PIP="python3 -m pip install"; elif command -v uv >/dev/null; then PIP="uv pip install --system";
else curl -sS https://bootstrap.pypa.io/get-pip.py | python3 >/dev/null 2>&1; PIP="python3 -m pip install"; fi
mkdir -p results/rl results/preds /workspace/payload
M=Qwen/Qwen3.5-9B; R=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MS=/workspace/merged_sft; MR=/workspace/merged_rl; MF=/workspace/merged_rft
export HF_HOME=/workspace/hf_cache TOKENIZERS_PARALLELISM=false PYTHONPATH=src VLLM_LOGGING_LEVEL=WARNING

payload() {
  python3 - <<'PY'
import json, glob, os, shutil
keep = ("id", "model", "variant", "engine", "output", "input_tokens", "output_tokens", "finish_reason", "correct",
        "prog_correct", "program_value", "gold")
os.makedirs("/workspace/payload", exist_ok=True)
for f in glob.glob("results/preds/q35-9b_rl*.jsonl") + glob.glob("results/preds/q35-9b_rft*.jsonl"):
    with open(f) as fi, open("/workspace/payload/" + os.path.basename(f), "w") as fo:
        for line in fi:
            r = json.loads(line); fo.write(json.dumps({k: r.get(k) for k in keep}, default=str) + "\n")
for f in glob.glob("results/preds/q35-9b_rl*.summary.json") + glob.glob("results/preds/q35-9b_rft*.summary.json") + \
         glob.glob("results/rl/*.json") + glob.glob("results/rl/*.txt") + glob.glob("results/rl/*slim.jsonl") + \
         glob.glob("data/rl/gate1.json") + glob.glob("data/rl/pool_inband_ids.txt"):
    shutil.copy(f, "/workspace/payload/")
for name, d in [("sft", "/workspace/checkpoints/sft_recreate"), ("grpo", "/workspace/checkpoints/grpo_rl"),
                ("rft", "/workspace/checkpoints/rft"), ("smoke", "/workspace/checkpoints/grpo_smoke")]:
    for fn in ("run_manifest.json", "train_log.jsonl"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            shutil.copy(p, f"/workspace/payload/{name}_{fn}")
PY
  grep -v '@P@ ' /workspace/job.log > /workspace/payload/job_log_full.txt 2>/dev/null   # never re-ship earlier payloads
  tar czf /workspace/payload.tgz -C /workspace payload
  log "PAYLOAD_BEGIN $(stat -c %s /workspace/payload.tgz) bytes"
  base64 -w 76 /workspace/payload.tgz | nl -ba -nrz -w6 -s ' ' | sed 's/^/@P@ /'
  log "PAYLOAD_END"
}
# watchdog (after payload() is defined): print whatever results exist, then stop the container
( sleep $(( END - $(date +%s) > 60 ? END - $(date +%s) : 60 )); log "WATCHDOG: deadline reached"; payload; log "FINQA_JOB_DONE"; sleep 900; kill -TERM 1 ) &
vgen() { timeout ${VTIMEOUT:-2400} python scripts/vllm_generate.py "$@" 2>&1 | grep --line-buffered -E "^\[vllm\]|Error|Traceback|error:" | cut -c1-400; }
ev() {  # ev <model_dir> <label>  : greedy evals on every eval set
  local md=$1 lb=$2
  vgen eval --model $md --label $lb --data data/processed/finqa_dev.jsonl --out results/preds/${lb}_direct_finqa_dev.jsonl
  vgen eval --model $md --label $lb --data data/processed/sec_fresh_eval.jsonl --out results/preds/${lb}_direct_sec_fresh.jsonl
  vgen eval --model $md --label $lb --data data/processed/financebench_eval.jsonl --ids-file results/subsets/financebench_numeric.txt --out results/preds/${lb}_direct_financebench_numeric.jsonl
  vgen eval --model $md --label $lb --data data/processed/tatqa_dev_dsl.jsonl --out results/preds/${lb}_direct_tatqa_dev_dsl.jsonl
  vgen eval --model $md --label $lb --data data/processed/finqa_train.jsonl data/processed/tatqa_train_dsl.jsonl --ids-file data/rl/rl_val_ids.txt --out results/preds/${lb}_direct_rl_val.jsonl
  python3 - "$lb" <<'PY'
import json, sys
from finqa.eval.scoring import score_output
lb = sys.argv[1]
ex = {json.loads(l)["id"]: json.loads(l) for l in open("data/processed/finqa_dev_corrected.jsonl")}
with open(f"results/preds/{lb}_direct_finqa_dev_corrected.jsonl", "w") as f:
    for l in open(f"results/preds/{lb}_direct_finqa_dev.jsonl"):
        r = json.loads(l)
        if r["id"] in ex:
            r.update(score_output(ex[r["id"]], r["output"])); f.write(json.dumps(r, default=str) + "\n")
PY
}
g3() {  # g3 <base_label> <cand_label> [--exploratory]
  python scripts/gonogo.py --out results/rl/g3_${2}.json ${3:-} \
    --pair finqa_dev results/preds/${1}_direct_finqa_dev.jsonl results/preds/${2}_direct_finqa_dev.jsonl \
    --pair finqa_dev_corrected results/preds/${1}_direct_finqa_dev_corrected.jsonl results/preds/${2}_direct_finqa_dev_corrected.jsonl \
    --pair sec results/preds/${1}_direct_sec_fresh.jsonl results/preds/${2}_direct_sec_fresh.jsonl \
    --pair financebench results/preds/${1}_direct_financebench_numeric.jsonl results/preds/${2}_direct_financebench_numeric.jsonl \
    --pair tatqa_dev results/preds/${1}_direct_tatqa_dev_dsl.jsonl results/preds/${2}_direct_tatqa_dev_dsl.jsonl \
    --pair rl_val results/preds/${1}_direct_rl_val.jsonl results/preds/${2}_direct_rl_val.jsonl 2>&1 | cut -c1-300
}

# ---------------- (0) environment ----------------
log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); code $(git rev-parse --short HEAD); MAX_HOURS=$MAX_HOURS"
for u in https://pypi.org/simple/trl/ https://github.com https://huggingface.co/api/models/Qwen/Qwen3.5-9B; do
  c=$(curl -s -o /dev/null -m 20 -w '%{http_code}' "$u"); [ "$c" = "000" ] && { log "FATAL network: $u"; kill -TERM 1; exit 1; }
done
log "pip install (image torch: $(python3 -c 'import torch; print(torch.__version__)'), vllm: $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null))"
timeout 1500 $PIP "transformers==5.24.1" "trl==1.19.0" "peft==0.22.0" \
  "accelerate>=1.12" "datasets>=4.7" pyyaml scipy flash-linear-attention 2>&1 | grep -E "^(Successfully|ERROR)" | cut -c1-300
python3 -c "import transformers, trl, peft, vllm, torch; print('versions', transformers.__version__, trl.__version__, peft.__version__, vllm.__version__, torch.__version__)" \
  || { log "FATAL import"; kill -TERM 1; exit 1; }
# fail fast if torch cannot use the GPU (e.g. host driver too old for the CUDA 13 image): never train on CPU
python3 -c "import torch; assert torch.cuda.is_available(); torch.ones(1).cuda(); print('cuda ok', torch.version.cuda)" \
  || { log "FATAL torch cannot use the GPU (driver/CUDA mismatch)"; kill -TERM 1; exit 1; }
log "deadline in $(( $(left) / 60 )) min"
$PIP --no-deps -e . 2>&1 | tail -1
bash scripts/download_data.sh 2>&1 | tail -1
python -m finqa.data.build --raw data/raw --out data/processed 2>&1 | tail -1 || fatal "data build"
for s in train dev; do python -m finqa.data.tatqa_dsl --in data/processed/tatqa_$s.jsonl --raw data/raw/TAT-QA/dataset_raw/tatqa_dataset_$s.json \
  --out data/processed/tatqa_${s}_dsl.jsonl --stats results/rl/tatqa_${s}_dsl_stats.json 2>&1 | tail -1; done
python scripts/apply_label_corrections.py > /dev/null 2>&1
[ -f data/processed/sec_fresh_eval.jsonl ] || fatal "sec_fresh_eval.jsonl missing (committed copy expected)"
# the committed RL candidates must resolve against the rebuilt data (same pinned commits)
python3 - <<'PY' || fatal "candidate ids do not resolve"
import json
ids = {json.loads(l)["id"] for f in ["data/processed/finqa_train.jsonl", "data/processed/tatqa_train_dsl.jsonl"] for l in open(f)}
want = [l.strip() for l in open("data/rl/candidates_ids.txt") if l.strip()]
miss = [i for i in want if i not in ids]
print("candidates", len(want), "missing", len(miss)); assert not miss
PY
log "data ready"
python3 -c "from huggingface_hub import snapshot_download as s; s('$M', revision='$R')" 2>&1 | tail -1
log "model downloaded"

# ---------------- (1) G0 toolchain smoke ----------------
MODE=grpo
python scripts/merge_lora.py --base $M --revision $R --out /workspace/base_resaved 2>&1 | grep -E "\[merge\]|Error" | cut -c1-300
head -20 results/subsets/finqa_dev_smoke20.txt > /tmp/smoke_ids.txt
VTIMEOUT=900 vgen eval --model /workspace/base_resaved --label smoke --data data/processed/finqa_dev.jsonl --ids-file /tmp/smoke_ids.txt --out /tmp/smoke_vllm.jsonl
if [ ! -s /tmp/smoke_vllm.jsonl ]; then
  log "G0: vLLM standalone FAILED -> HF fallback (SFT re-creation + HF evals only)"; MODE=hf
else
  # G0 prompts: the 2 longest candidates first (worst-case memory), then easy ones
  python3 -c "
import json; c=[json.loads(l) for l in open('data/rl/candidates.jsonl')]; c=[x for x in c if not x['rl_val']]
L=sorted(c, key=lambda x: -x['ntok'])[:2]; E=[x for x in c if x['stratum']=='easy'][:14]
open('/tmp/g0_ids.txt','w').write('\n'.join(x['id'] for x in L+E)+'\n')"
  timeout 1200 python -m finqa.train.grpo --config configs/grpo_rl_9b_a100.yaml --override model=/workspace/base_resaved \
    include_ids_file=/tmp/g0_ids.txt max_steps=2 grad_accum=1 shuffle_dataset=false save_steps=1000 output_dir=/workspace/checkpoints/grpo_smoke 2>&1 \
    | grep --line-buffered -E "\[grpo\]|Error|Traceback|out of memory|step_time" | cut -c1-400
  if [ -d /workspace/checkpoints/grpo_smoke/final ]; then log "G0: TRL vLLM-colocate GRPO OK"; else log "G0: GRPO colocate FAILED -> RFT arm"; MODE=rft; fi
fi
rm -rf /workspace/base_resaved /workspace/checkpoints/grpo_smoke/final

# ---------------- (2) SFT re-creation ----------------
log "SFT re-creation start (bf16 LoRA, 6,160 FinQA train, 1 epoch)"
timeout 7200 python -m finqa.train.sft --config configs/sft_recreate_bf16_80g.yaml --override max_train_hours=1.6 2>&1 | grep --line-buffered -E "\[sft\]|Error|Traceback|out of memory|'loss'" | cut -c1-300
[ -d /workspace/checkpoints/sft_recreate/final ] || fatal "SFT re-creation"
if [ "$MODE" = hf ]; then
  for d in finqa_dev sec_fresh_eval; do python -m finqa.eval.runner --adapter hf --batch-size 8 --max-new-tokens 160 --model $M --revision $R \
    --lora /workspace/checkpoints/sft_recreate/final --data data/processed/$d.jsonl --out results/preds/q35-9b_rl0hf_direct_$d.jsonl 2>&1 | tail -1; done
  payload; log "FINQA_JOB_DONE"; sleep 1800; kill -TERM 1; exit 0
fi
python scripts/merge_lora.py --base $M --revision $R --adapters /workspace/checkpoints/sft_recreate/final --out $MS 2>&1 | grep -E "\[merge\]|Error" | cut -c1-300
[ -f $MS/config.json ] || fatal "merge SFT"

# ---------------- (3) step-0 evals ----------------
log "step-0 evals (re-created SFT = RL baseline)"
ev $MS q35-9b_rl0

# ---------------- (4) pre-pass + pool + G1 ----------------
log "pre-pass: pass@8 at T=1.0 on $(wc -l < data/rl/candidates_ids.txt) candidates"
VTIMEOUT=3600 vgen passk --model $MS --n 8 --temperature 1.0 --max-tokens 128 --max-model-len 2304 \
  --data data/processed/finqa_train.jsonl data/processed/tatqa_train_dsl.jsonl --ids-file data/rl/candidates_ids.txt --out results/rl/prepass.jsonl
[ -s results/rl/prepass.jsonl ] || fatal "pre-pass"
python3 - <<'PY'
import json
with open("results/rl/prepass_slim.jsonl", "w") as f:
    for l in open("results/rl/prepass.jsonl"):
        r = json.loads(l); s = r.pop("samples")
        if r["k_prog"] == 0:  # keep the texts of a few 0/8 prompts for the manual audit
            r["sample_texts"] = [x["text"] for x in s[:2]]
        f.write(json.dumps(r) + "\n")
PY
python scripts/build_rl_pool.py --prepass results/rl/prepass.jsonl --val-greedy results/preds/q35-9b_rl0_direct_rl_val.jsonl --out data/rl 2>&1 | cut -c1-300
cp data/rl/gate1.json results/rl/gate1.json
G1=$(python3 -c "import json; print(json.load(open('data/rl/gate1.json'))['GO'])")
[ "$MODE" = grpo ] && [ "$G1" != True ] && { log "G1: NO-GO for GRPO -> RFT arm"; MODE=rft; }
log "G1=$G1 MODE=$MODE"
payload   # early payload (step-0 evals, pre-pass summary, G1): later payloads supersede it

# ---------------- (5) GRPO under the budget deadline ----------------
RESERVE_S=${RESERVE_S:-2700}   # final merge + evals + G3 + payload
if [ "$MODE" = grpo ] && [ $(( $(left) - RESERVE_S )) -lt 2700 ]; then
  log "GRPO skipped: only $(( ($(left) - RESERVE_S) / 60 )) min of training budget left"; MODE=none
fi
if [ "$MODE" = grpo ]; then
  export GRPO_DEADLINE_EPOCH=$(( END - RESERVE_S ))
  log "GRPO start (deadline in $(( (GRPO_DEADLINE_EPOCH - $(date +%s)) / 60 )) min)"
  timeout $(( GRPO_DEADLINE_EPOCH - $(date +%s) + 900 )) python -m finqa.train.grpo --config configs/grpo_rl_9b_a100.yaml 2>&1 \
    | grep --line-buffered -E "\[grpo\]|Error|Traceback|out of memory" | cut -c1-400
  python3 - <<'PY'
import json
L = [json.loads(l) for l in open("/workspace/checkpoints/grpo_rl/train_log.jsonl")] if __import__("os").path.exists("/workspace/checkpoints/grpo_rl/train_log.jsonl") else []
for r in L[::5] + L[-1:]:
    print("[grpo-log]", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in (
        "step", "reward", "reward_std", "frac_reward_zero_std", "entropy", "rewards/program_ok/mean", "rewards/official_prog/mean",
        "rewards/gate_fail/mean", "rewards/p_not_official/mean", "completions/mean_length", "step_time")})
PY
  FIN=/workspace/checkpoints/grpo_rl/final
  if [ ! -d $FIN ]; then  # e.g. killed by timeout: fall back to the newest checkpoint
    CK=$(ls -d /workspace/checkpoints/grpo_rl/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1); [ -n "$CK" ] && FIN=$CK
  fi
  if [ -d "$FIN" ]; then
    python scripts/merge_lora.py --base $MS --adapters $FIN --out $MR 2>&1 | grep -E "\[merge\]|Error" | cut -c1-300
    log "final evals (GRPO)"; VTIMEOUT=$(( $(left) / 6 > 300 ? $(left) / 6 : 300 )) ev $MR q35-9b_rl1; g3 q35-9b_rl0 q35-9b_rl1; payload
    if [ $(left) -gt 1200 ] && [ "$(python3 -c "import json; print(json.load(open('results/rl/g3_q35-9b_rl1.json'))['G3']['ADOPT'])")" = True ]; then
      # pre-registered confirmatory run: FinQA TEST, once, only after the configuration is frozen and adopted on dev
      log "G3 ADOPT -> confirmatory FinQA test (run once)"
      vgen eval --final-test --model $MS --label q35-9b_rl0 --data data/processed/finqa_test.jsonl --out results/preds/q35-9b_rl0_direct_finqa_test.jsonl
      vgen eval --final-test --model $MR --label q35-9b_rl1 --data data/processed/finqa_test.jsonl --out results/preds/q35-9b_rl1_direct_finqa_test.jsonl
      python scripts/gonogo.py --out results/rl/test_q35-9b_rl1.json --pair finqa_test results/preds/q35-9b_rl0_direct_finqa_test.jsonl \
        results/preds/q35-9b_rl1_direct_finqa_test.jsonl 2>&1 | cut -c1-300
    fi
  else
    log "GRPO produced no adapter -> RFT arm"; MODE=rft
  fi
fi

# ---------------- (6) RFT arm (fallback, or if >= 40 min of budget remain) ----------------
LEFT=$(left)
if { [ "$MODE" = rft ] && [ $LEFT -gt 2400 ]; } || [ $LEFT -gt 4200 ]; then
  log "RFT arm ($(wc -l < data/rl/rft_train.jsonl) verified self-generated programs; $(( LEFT / 60 )) min left)"
  timeout $(( LEFT - 1500 > 600 ? LEFT - 1500 : 600 )) python -m finqa.train.sft --config configs/rft_9b.yaml --override max_train_hours=0.6 2>&1 \
    | grep --line-buffered -E "\[sft\]|Error|Traceback|out of memory" | cut -c1-300
  if [ -d /workspace/checkpoints/rft/final ]; then
    python scripts/merge_lora.py --base $MS --adapters /workspace/checkpoints/rft/final --out $MF 2>&1 | grep -E "\[merge\]|Error" | cut -c1-300
    log "final evals (RFT)"; VTIMEOUT=$(( $(left) / 6 > 300 ? $(left) / 6 : 300 )) ev $MF q35-9b_rft
    EXPL=""; [ -d $MR ] && EXPL="--exploratory"   # RFT is the secondary arm whenever GRPO ran (multiplicity)
    g3 q35-9b_rl0 q35-9b_rft $EXPL
  fi
fi

payload
log "FINQA_JOB_DONE"
sleep 1800
kill -TERM 1
