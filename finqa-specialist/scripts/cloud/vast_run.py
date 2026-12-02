"""Vast.ai launcher for the 9B QLoRA SFT + evaluation job, with a hard dollar cap.

  python scripts/cloud/vast_run.py plan                    # search offers, print choice + worst-case cost (no spend)
  python scripts/cloud/vast_run.py launch --confirm        # create instance (refuses if worst case > --max-usd)
  python scripts/cloud/vast_run.py watch                   # poll status/logs, enforce cap, fetch payload, destroy
  python scripts/cloud/vast_run.py destroy                 # destroy the instance recorded in the state file

Key handling: read from ~/.config/vastai/vast_api_key (never printed, never sent to the instance, never
committed). Sent as the ``api_key`` query parameter because this environment's proxy strips Authorization
headers to console.vast.ai. The code is shipped to the instance as a compressed bundle in an environment
variable (no git push required); results return through the instance log (base64 payload) and are rescored
locally with the same evaluator.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
API = "https://console.vast.ai/api/v0"
STATE = ROOT / "results/cloud/vast_state.json"
IMAGE = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel"
BUNDLE_FILES = [
    "pyproject.toml", "requirements-gpu.txt", "Makefile",
    "src/finqa/__init__.py", "src/finqa/dsl.py", "src/finqa/answers.py", "src/finqa/prompts.py",
    "src/finqa/data/__init__.py", "src/finqa/data/build.py",
    "src/finqa/eval/__init__.py", "src/finqa/eval/adapters.py", "src/finqa/eval/runner.py",
    "src/finqa/eval/scoring.py", "src/finqa/eval/metrics.py",
    "src/finqa/train/__init__.py", "src/finqa/train/sft.py",
    "src/finqa/sec/__init__.py", "src/finqa/sec/xbrl_eval.py",
    "src/finqa/synth/__init__.py",
    "scripts/download_data.sh", "scripts/select_checkpoint.py", "scripts/cloud/vast_job.sh", "scripts/make_tables.py",
    "configs/sft_gpu_q35_9b.yaml",
    "results/subsets/finqa_dev_val100.txt", "results/subsets/finqa_dev_select60.txt",
    "results/subsets/financebench_numeric.txt",
]


def key() -> str:
    p = Path(os.path.expanduser("~/.config/vastai/vast_api_key"))
    return p.read_text().strip()


def api(method: str, path: str, **kw):
    params = kw.pop("params", {}) or {}
    params["api_key"] = key()
    for attempt in range(4):
        try:
            r = requests.request(method, f"{API}{path}", params=params, timeout=60, **kw)
            if r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            return r
        except requests.RequestException as e:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)


def search(min_ram_gb: int, max_dph: float, gpus: list[str], bad_machines=(), min_cuda: float = 12.8):
    q = {"num_gpus": {"eq": 1}, "rentable": {"eq": True}, "verified": {"eq": True},
         "reliability2": {"gt": 0.98}, "disk_space": {"gt": 120}, "inet_down": {"gt": 300},
         "gpu_ram": {"gte": min_ram_gb * 1000}, "cuda_max_good": {"gte": min_cuda},
         "dph_total": {"lte": max_dph}, "order": [["dph_total", "asc"]], "type": "on-demand", "limit": 50}
    r = requests.get(f"{API}/bundles/", params={"q": json.dumps(q)}, timeout=60)
    r.raise_for_status()
    # exclude hosts where Hugging Face / GitHub access is commonly blocked or throttled
    blocked = ("China", ", CN", "Hong Kong")
    offers = [o for o in r.json().get("offers", []) if (not gpus or o.get("gpu_name") in gpus)
              and not any(b in (o.get("geolocation") or "") for b in blocked)
              and o.get("machine_id") not in set(bad_machines)]
    return sorted(offers, key=lambda o: o["dph_total"])


def build_bundle() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for f in BUNDLE_FILES:
            tf.add(ROOT / f, arcname=f)
    return base64.b64encode(buf.getvalue()).decode()


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2))


def cmd_plan(a):
    offers = search(a.min_gpu_ram, a.max_dph, a.gpus, load_state().get("bad_machine_ids", []), a.min_cuda)
    if not offers:
        sys.exit("no matching offers")
    for o in offers[:8]:
        print(f"  offer {o['id']}: {o['gpu_name']} {o['gpu_ram']/1000:.0f}GB ${o['dph_total']:.3f}/h "
              f"rel={o.get('reliability2',0):.3f} cuda={o.get('cuda_max_good')} {o.get('geolocation','?')} "
              f"disk={o.get('disk_space',0):.0f}GB down={o.get('inet_down',0):.0f}Mbps")
    best = offers[0]
    rate = best["dph_total"] * BILLING_MARGIN
    hours = min(a.max_hours, (a.max_usd - a.reserve_usd) / rate)
    print(f"choice: offer {best['id']} {best['gpu_name']} at ${best['dph_total']:.3f}/h listed (${rate:.3f}/h with the "
          f"{BILLING_MARGIN:.2f}x billing margin); hard cap {hours:.1f} h -> worst case ${rate*hours:.2f} "
          f"(+ storage reserve ${a.reserve_usd}) <= ${a.max_usd}")
    return best, hours


def cmd_launch(a):
    s = load_state()
    if s.get("instance_id") and not s.get("destroyed"):
        sys.exit(f"instance {s['instance_id']} already recorded; run watch/destroy first")
    best, hours = cmd_plan(a)
    if best["dph_total"] * BILLING_MARGIN * hours + a.reserve_usd > a.max_usd:
        sys.exit("ABORT: worst case exceeds --max-usd")
    run_job = (f"setsid nohup bash -c 'bash {a.job} 2>&1 | tee -a /workspace/job.log | tee /proc/1/fd/1' "
               ">/dev/null 2>&1 &")
    # absolute job deadline: 10 min before the hard cap, counted from instance creation (includes image pull)
    env = {"MAX_HOURS": str(int(hours)), "MAX_HOURS_F": f"{hours:.2f}", "DEADLINE_EPOCH": str(int(time.time() + hours * 3600 - 600)), "EPOCHS": str(a.epochs), "HOURLY_USD": f"{best['dph_total']:.4f}",
           "PYTHONUNBUFFERED": "1"}
    if a.clone:
        # public branch pushed at a fixed commit: clone it (no bundle size limits)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        onstart = ("mkdir -p /workspace && cd /workspace && (command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git unzip)) && "
                   f"git clone -q {a.repo_url} repo && cd repo && git checkout -q {sha} && cd finqa-specialist && " + run_job)
        print(f"clone mode: {a.repo_url} @ {sha[:10]}")
    else:
        bundle = build_bundle()
        print(f"bundle: {len(bundle)} base64 chars")
        # Vast limits: total env <= 32KB, onstart <= 16KB -> split the bundle across both.
        head, rest = bundle[:30000], bundle[30000:]
        onstart = ("mkdir -p /workspace/repo/finqa-specialist && cd /workspace/repo/finqa-specialist && "
                   f"printf '%s%s' \"$CODE_B64\" '{rest}' | base64 -d | tar xJ && " + run_job)
        env["CODE_B64"] = head
    if len(onstart) > 15800:
        sys.exit(f"ABORT: onstart too long ({len(onstart)} chars); trim the bundle")
    if not a.confirm:
        print("DRY RUN: add --confirm to create the instance.")
        return
    body = {"client_id": "me", "image": a.image, "env": env, "disk": a.disk, "label": a.label,
            "onstart": onstart, "runtype": "ssh"}
    r = api("PUT", f"/asks/{best['id']}/", json=body)
    print("create:", r.status_code, r.text[:500])
    if not r.ok:
        sys.exit("create failed (no instance created)")
    iid = r.json().get("new_contract")
    prev = load_state()
    history = prev.get("history", []) + ([{k: prev.get(k) for k in ("instance_id", "gpu", "dph", "created", "destroyed_at", "destroy_reason")}] if prev.get("instance_id") else [])
    save_state({"instance_id": iid, "offer_id": best["id"], "machine_id": best.get("machine_id"), "gpu": best["gpu_name"],
                "dph": best["dph_total"], "created": time.time(), "max_usd": a.max_usd, "max_hours": hours, "destroyed": False,
                "bad_machine_ids": prev.get("bad_machine_ids", []), "history": history})
    print(f"instance {iid} created; run: python scripts/cloud/vast_run.py watch")


def show(iid):
    r = api("GET", f"/instances/{iid}/")
    if not r.ok:
        return {"error": r.status_code}
    d = r.json()
    return d.get("instances", d) if isinstance(d, dict) else d


def fetch_logs(iid, tail="400", wait_s=90) -> str:
    r = api("PUT", f"/instances/request_logs/{iid}/", json={"tail": tail})
    if not r.ok:
        return ""
    j = r.json()
    url = j.get("result_url") or j.get("temp_download_url")
    if not url:
        return ""
    time.sleep(6)  # the same S3 key is reused per instance: give Vast time to overwrite the previous copy
    for _ in range(int(wait_s / 1.5)):
        time.sleep(1.5)
        g = requests.get(url, timeout=60)
        if g.status_code == 200:
            return g.text
    return ""


def destroy(iid, why):
    """Retries: a failed destroy leaves a GPU billing, so it must not give up on one transient error."""
    status = None
    for attempt in range(6):
        try:
            r = api("DELETE", f"/instances/{iid}/")
            status = r.status_code
            if r.ok or r.status_code == 404:
                break
        except Exception as e:  # noqa: BLE001
            print(f"destroy attempt {attempt + 1} failed: {e!r}")
        time.sleep(10 * (attempt + 1))
    ok = status is not None and (200 <= status < 300 or status == 404)
    s = load_state()
    s.update({"destroyed": ok, "destroy_reason": why, "destroyed_at": time.time()})
    save_state(s)
    print(f"destroy {iid}: {status} ({why})" + ("" if ok else "  !!! DESTROY FAILED - destroy it by hand in the Vast console"))


PAYLOAD_DIR = "results/cloud/payload"
# The RL run's offer listed $0.873/h but the credit fell at ~$1.00/h (+15%, presumably storage and fees): cap estimates
# use the listed price times this margin unless a higher observed or live rate is known.
BILLING_MARGIN = 1.15


def last_payload_block(text: str) -> str:
    """The job may print several payloads (an early one after the final evals, a final one at the end): use the last
    block that has both its PAYLOAD_BEGIN and PAYLOAD_END lines, so chunks of different payloads never mix."""
    lines = text.splitlines()
    ends = [i for i, l in enumerate(lines) if "PAYLOAD_END" in l]
    for j in range(len(ends) - 1, -1, -1):
        lo = ends[j - 1] + 1 if j else 0
        begins = [i for i in range(lo, ends[j]) if "PAYLOAD_BEGIN" in lines[i]]
        if begins:   # a block whose BEGIN was cut off by the log tail is skipped (it cannot be complete)
            return "\n".join(lines[begins[-1]:ends[j] + 1])
    return ""


def extract_payload(text: str) -> bool:
    text = last_payload_block(text)
    chunks = {}
    for l in text.splitlines():
        m = re.search(r"@P@ (\d{6}) ([A-Za-z0-9+/=]+)\s*$", l)
        if m:
            chunks[int(m.group(1))] = m.group(2)  # numbered lines: duplicates in the log are harmless
    if not chunks or "PAYLOAD_END" not in text:
        return False
    if sorted(chunks) != list(range(1, max(chunks) + 1)):
        print(f"payload incomplete: {len(chunks)} of {max(chunks)} lines")
        return False
    raw = base64.b64decode("".join(chunks[i] for i in sorted(chunks)))
    out = ROOT / PAYLOAD_DIR
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if not m.isfile() or not re.fullmatch(r"[\w.\-]+", name):
                continue  # only plain files with safe names (payload is untrusted remote data)
            (out / name).write_bytes(tf.extractfile(m).read())
    print(f"payload extracted to {out}")
    return True


def last_chance_payload(iid) -> bool:
    """Before a cap- or status-triggered destroy: one more long log fetch, so a payload printed late is not lost with the
    container (run of 2026-12-02: log fetches returned nothing for the last 45 min and the payload went down with the
    instance). Bounded: two fetches of at most ~250 s each. Never raises."""
    for tail in ("60000", "30000"):
        try:
            logs = fetch_logs(iid, tail=tail, wait_s=240)
            if logs:
                (ROOT / "results/cloud/job_log_tail.txt").write_text(
                    "\n".join(l for l in logs.splitlines() if "@P@" not in l)[-200000:])
                if "PAYLOAD_END" in logs and extract_payload(logs):
                    return True
        except Exception as e:  # noqa: BLE001 - the destroy that follows must always run
            print(f"last-chance fetch failed: {e!r}")
    return False


def _safe(fn, default, what):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - a transient API/network error must not stop the cap enforcement
        print(f"{what} failed: {e!r}")
        return default


def cmd_watch(a):
    s = load_state()
    iid = s["instance_id"]
    last_print, n_empty = "", 0
    while True:
        inst = _safe(lambda: show(iid), None, "status query")
        status = (inst or {}).get("actual_status") or (inst or {}).get("cur_state")
        # bill at the highest of the offer price, a recorded observed rate and the live instance price
        dph = max(s["dph"] * BILLING_MARGIN, s.get("dph_actual") or 0, float((inst or {}).get("dph_total") or 0))
        elapsed_h = (time.time() - s["created"]) / 3600
        spent_est = elapsed_h * dph
        logs = _safe(lambda: fetch_logs(iid), "", "log fetch") if status == "running" else ""
        if "FINQA_JOB_DONE" in logs or "PAYLOAD_BEGIN" in logs or "PAYLOAD_END" in logs:
            logs = _safe(lambda: fetch_logs(iid, tail="30000", wait_s=300), "", "long log fetch") or logs  # full payload
        prog = [l for l in logs.splitlines() if l.startswith(("[finqa-job", "[finqa-rl", "[grpo", "[vllm]", "[sft]", "G0", "G1")) or "'loss'" in l or "eval_loss" in l]
        tail = "\n".join(prog[-6:])
        n_empty = 0 if logs else n_empty + 1
        new = (tail if tail != last_print else "(no new job lines)") if logs else f"(log fetch returned nothing; {n_empty} in a row)"
        print(f"--- {time.strftime('%H:%M:%S')} status={status} elapsed={elapsed_h:.2f}h est=${spent_est:.2f} (${dph:.3f}/h)\n{new}", flush=True)
        if logs:
            last_print = tail
            (ROOT / "results/cloud").mkdir(parents=True, exist_ok=True)
            (ROOT / "results/cloud/job_log_tail.txt").write_text("\n".join(l for l in logs.splitlines() if "@P@" not in l)[-200000:])
        # extract every complete payload as it appears (early ones are partial results kept in case later fetches
        # fail); destroy only once the job says it is done
        got = "PAYLOAD_END" in logs and _safe(lambda: extract_payload(logs), False, "payload extraction")
        if got and "FINQA_JOB_DONE" in logs:
            destroy(iid, "job done, payload retrieved")
            return
        if spent_est + 0.3 >= s["max_usd"] or elapsed_h >= s["max_hours"] + 0.25:
            got = status == "running" and last_chance_payload(iid)
            destroy(iid, "budget/time cap" + (" (payload retrieved on last fetch)" if got else ""))
            return
        if status in ("exited", "offline", "unknown") and elapsed_h > 0.3:
            got = "FINQA_JOB_DONE" in logs or last_chance_payload(iid)   # a stopped container may still serve its log
            destroy(iid, f"status {status}" + (" (payload retrieved on last fetch)" if got else ""))
            return
        if status in (None, "loading", "created") and elapsed_h > 0.5:
            destroy(iid, "stuck loading > 30 min")
            return
        time.sleep(a.poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "launch", "watch", "destroy", "status"])
    ap.add_argument("--max-usd", type=float, default=8.0)
    ap.add_argument("--reserve-usd", type=float, default=0.5)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--max-dph", type=float, default=1.0)
    ap.add_argument("--min-gpu-ram", type=int, default=40)
    ap.add_argument("--gpus", nargs="*", default=["L40S", "A100 SXM4", "A100 PCIE", "A100X", "RTX 6000Ada", "A6000", "L40"])
    ap.add_argument("--disk", type=int, default=120)
    ap.add_argument("--min-cuda", type=float, default=12.8, help="host driver CUDA; 13.0 for vllm/vllm-openai:v0.30.0")
    ap.add_argument("--image", default=IMAGE, help="docker image, e.g. vllm/vllm-openai:v0.30.0 for the RL job")
    ap.add_argument("--label", default="finqa-9b")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--job", default="scripts/cloud/vast_job.sh")
    ap.add_argument("--clone", action="store_true", help="clone the pushed branch at HEAD instead of shipping a bundle")
    ap.add_argument("--repo-url", default="https://github.com/Neil456/Neil456")
    ap.add_argument("--payload-dir", default="results/cloud/payload")
    a = ap.parse_args()
    global PAYLOAD_DIR
    PAYLOAD_DIR = a.payload_dir
    if a.cmd == "plan":
        cmd_plan(a)
    elif a.cmd == "launch":
        cmd_launch(a)
    elif a.cmd == "watch":
        cmd_watch(a)
    elif a.cmd == "status":
        s = load_state()
        print(json.dumps(s, indent=1))
        if s.get("instance_id"):
            i = show(s["instance_id"])
            print({k: (i or {}).get(k) for k in ("actual_status", "cur_state", "gpu_name", "dph_total", "status_msg")})
    elif a.cmd == "destroy":
        destroy(load_state()["instance_id"], "manual")


if __name__ == "__main__":
    main()
