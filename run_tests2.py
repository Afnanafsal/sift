import json, subprocess, sys, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent
PY = BASE / ".venv" / "Scripts" / "python.exe"
QUESTIONS = json.loads((BASE / "tests2.json").read_text(encoding="utf-8"))
OUT = BASE / "test_results2.jsonl"

done_ids = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line: continue
        try:
            done_ids.add(json.loads(line)["id"])
        except: pass

def run_one(q):
    cmd = [str(PY), str(BASE / "ask_once.py"), q, "--ctx", "2048", "--n-results", "8", "--max-tokens", "180"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(BASE), timeout=300)
    out = (p.stdout or "").strip()
    for line in reversed(out.splitlines()):
        line=line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except:
                pass
    err = (p.stderr or p.stdout or "").strip().splitlines()[-5:]
    return {"answer": "ERROR: " + " | ".join(err), "sources": []}

for item in QUESTIONS:
    if item["id"] in done_ids:
        continue
    t0=time.time()
    r = run_one(item["question"])
    dt=round(time.time()-t0,1)
    row = {"id": item["id"], "question": item["question"], "expected": item["expected_answer"], "type": item["type"], "answer": r.get("answer",""), "sources": r.get("sources",[]), "seconds": dt}
    print(f"[{item['id']}/37] {dt}s | {item['question']}")
    print(f"  -> {row['answer'][:180]}")
    with OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("DONE")


