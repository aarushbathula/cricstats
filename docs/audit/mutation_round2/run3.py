"""Mutation runner: python run2.py <mutants_module> <out.jsonl> [ids...]. 3 workers, each with its own copy of the tree."""
import json, os, re, shutil, subprocess, sys, threading, time, queue, importlib.util
from pathlib import Path

BASE = Path(os.environ.get("MUT_WORKDIR", "mutation_work"))
SRC = BASE / "mut3"
PY = os.environ.get("MUT_PYTHON", sys.executable)
TIMEOUT = int(os.environ.get('MUT_TIMEOUT','300'))

spec = importlib.util.spec_from_file_location("mm", sys.argv[1]); mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
OUT = Path(sys.argv[2])
args = sys.argv[3:]
match = next((a[6:] for a in args if a.startswith("match=")), None)
skip = next((a[5:] for a in args if a.startswith("skip=")), None)
only = {a for a in args if "=" not in a}
M = [m for m in mm.M if (not only or m[0] in only) and (match is None or re.match(match, m[0])) and (skip is None or not re.match(skip, m[0]))]
done = set()
if OUT.exists():
    done = {json.loads(l)["id"] for l in OUT.read_text().splitlines() if l.strip()}
M = [m for m in M if m[0] not in done]

env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")


def worker(n, q, lock):
    w = BASE / f"x{n}"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir()
    for d in ("src", "tests", "docs", "results"):
        shutil.copytree(SRC / d, w / d)
    for f in ("pytest.ini", "requirements.txt", "README.md"):
        shutil.copy(SRC / f, w / f)
    while True:
        try:
            i, f, old, new, note, sev, stages = q.get_nowait()
        except queue.Empty:
            return
        p = w / "src/t20skill" / f"{f}.py"
        orig = (SRC / "src/t20skill" / f"{f}.py").read_text()
        t0 = time.time()
        status, failed, err, stage_killed = "survived", [], [], None
        if orig.count(old) != 1:
            status = "BADPATCH"
            err = [f"count={orig.count(old)}"]
        else:
            new_src = orig.replace(old, new)
            try:
                compile(new_src, f, "exec")
            except SyntaxError as e:
                status, err = "BADPATCH", [str(e)]
        if status != "BADPATCH":
            line = orig[:orig.index(old)].count("\n") + 1
            try:
                p.write_text(new_src)
                for si, st in enumerate(stages):
                    left = TIMEOUT - (time.time() - t0)
                    if left <= 5:
                        status = "timeout"; break
                    try:
                        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", f"--basetemp={BASE}/tmpx{n}", *__import__("shlex").split(st)],
                                           cwd=w, env=env, capture_output=True, text=True, timeout=left)
                    except subprocess.TimeoutExpired:
                        status = "timeout"; break
                    out = r.stdout
                    if r.returncode != 0:
                        status = "killed" if r.returncode == 1 else f"exit{r.returncode}"
                        failed = re.findall(r"^(?:FAILED|ERROR) (.*)$", out, re.M)[:1]
                        err = [l for l in out.splitlines() if l.startswith("E ")][:2]
                        stage_killed = st
                        break
            finally:
                p.write_text(orig)
        else:
            line = 0
        with lock:
            with OUT.open("a") as fh:
                fh.write(json.dumps(dict(id=i, file=f, line=line, note=note, sev=sev, status=status, stage=stage_killed, failed=failed, err=err, secs=round(time.time() - t0))) + "\n")


q, lock = queue.Queue(), threading.Lock()
for m in M:
    q.put(m)
ts = [threading.Thread(target=worker, args=(n, q, lock)) for n in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]
print("done", len(M))
