#!/usr/bin/env python3
"""Generate consistent 7-size (200..1400) AF3 MSA jobs and benchmark historical milestones vs main."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HIST_PATH = os.path.expanduser("~/af3_7len_history.json")
SIZES = [200, 400, 600, 800, 1000, 1200, 1400]
ALL_SIZES = [200, 261, 400, 600, 800, 1000, 1200, 1400]
REPO = "/home/shadeform/colabfold-cuda"

MILESTONES = [
    ("main", "1063c963", "/home/shadeform/colabfold-cuda-main/cf-af3", False),
    ("X71",  "916db7f4", "/tmp/cf-af3-x71",      True),
    ("X70",  "ba9dc5ad", "/tmp/cf-af3-x70",      True),
    ("X68",  "989d9ade", "/tmp/cf-af3-x68",      True),
    ("X65",  "0e7cd4d6", "/tmp/cf-af3-x65",      True),
    ("X59",  "450aa28a", "/tmp/cf-af3-x59",      True),
    ("X49",  "057e647e", "/tmp/cf-af3-x49",      True),
    ("X39",  "7388d376", "/tmp/cf-af3-x39",      True),
    ("X25",  "777ba7db", "/tmp/cf-af3-x25final", True),
    ("X11",  "0c6a303",  "/tmp/cf-af3-x11final", True),
]


def slice_a3m_seq(s, target_len):
    # Strip lowercase insertions for clean tiling/slicing to exact target_len match columns
    cols = [c for c in s if not c.islower()]
    if len(cols) == 0:
        return "-" * target_len
    out = []
    while len(out) < target_len:
        out.extend(cols)
    return "".join(out[:target_len])


def ensure_jobs():
    base = json.load(open("/tmp/job_5caj_261.json"))
    p0 = base["sequences"][0]["protein"]
    seq0 = p0["sequence"]
    msa_lines = p0["unpairedMsa"].splitlines()
    # Keep up to 1024 sequences (2048 lines: header + seq)
    pairs = []
    for i in range(0, len(msa_lines) - 1, 2):
        if msa_lines[i].startswith(">"):
            pairs.append((msa_lines[i], msa_lines[i + 1]))
        if len(pairs) >= 1024:
            break

    paths = {}
    paths[261] = "/tmp/job_5caj_261.json"
    for L in SIZES:
        out_path = f"/tmp/bench7_{L}.json"
        paths[L] = out_path
        if os.path.exists(out_path):
            continue
        rep = (L + len(seq0) - 1) // len(seq0)
        seqL = (seq0 * rep)[:L]
        new_msa = []
        for idx, (hdr, mseq) in enumerate(pairs):
            new_msa.append(hdr)
            new_msa.append(seqL if idx == 0 else slice_a3m_seq(mseq, L))
        job = {
            "name": f"bench7_5caj_{L}",
            "modelSeeds": [1],
            "sequences": [{
                "protein": {
                    "id": "A",
                    "sequence": seqL,
                    "unpairedMsa": "\n".join(new_msa) + "\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }],
            "dialect": "alphafold3",
            "version": 1,
        }
        with open(out_path, "w") as f:
            json.dump(job, f)
    return paths


def start_srv(bin_path, flags):
    d = tempfile.mkdtemp(prefix="b7srv_")
    cmd = [bin_path, "--model=af3", f"--serve={d}"] + flags
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    buf = []
    while time.time() - t0 < 120:
        if p.poll() is not None:
            raise RuntimeError(f"Server died ({p.returncode}): {''.join(buf)}")
        line = p.stdout.readline()
        if line:
            buf.append(line)
            if "serving" in line.lower():
                return p, d
    p.kill()
    raise RuntimeError(f"Server timeout: {''.join(buf)}")


def stop_srv(p, d):
    try:
        p.terminate()
        p.wait(timeout=10)
    except Exception:
        p.kill()
        p.wait(timeout=5)
    time.sleep(0.4)
    shutil.rmtree(d, ignore_errors=True)


def call_srv(bin_path, d, job, seed=1):
    out_d = tempfile.mkdtemp(prefix="b7cli_")
    try:
        cmd = [bin_path, f"--server={d}", f"--job={job}", "--recycles=10", "--samples=5", f"--seed={seed}", f"--out={out_d}/out"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"Client err {r.returncode}: {r.stdout[-500:]}")
        txt = r.stdout
        m_tot = re.search(r"total\s+([0-9.]+)\s*ms", txt)
        tot = float(m_tot.group(1)) if m_tot else float(re.findall(r"([0-9.]+)\s*ms", txt)[-1])
        m_pl = re.search(r"pLDDT[ =]+([0-9.]+)", txt)
        return tot, (float(m_pl.group(1)) if m_pl else 0.0)
    finally:
        shutil.rmtree(out_d, ignore_errors=True)


def measure_bin(bin_path, flags, paths):
    res = {}
    p, d = start_srv(bin_path, flags)
    try:
        for L in ALL_SIZES:
            job = paths[L]
            call_srv(bin_path, d, job)  # warm
            t1, pl = call_srv(bin_path, d, job)
            res[str(L)] = round(t1, 1)
            print(f"    L={L:4d}: {t1:8.1f} ms (pLDDT {pl:.2f})", flush=True)
    finally:
        stop_srv(p, d)
    return res


def get_commit_ts(sha):
    if sha == "NOW":
        t = int(time.time())
        return t, time.strftime("%Y-%m-%d %H:%M", time.gmtime(t))
    # Resolve in main repo or main worktree
    for r in [REPO, "/home/shadeform/colabfold-cuda-main"]:
        try:
            out = subprocess.check_output(["git", "-C", r, "show", "-s", "--format=%at|%ai", sha], text=True, stderr=subprocess.DEVNULL).strip()
            ts, iso = out.split("|", 1)
            return int(ts), iso[:16]
        except Exception:
            pass
    return 0, ""


def main():
    paths = ensure_jobs()
    hist = json.load(open(HIST_PATH)) if os.path.exists(HIST_PATH) else {"sizes": SIZES, "entries": {}}

    milestones = list(MILESTONES)
    only = None
    if len(sys.argv) >= 4 and sys.argv[1] == "--add":
        tag, sha, bin_path = sys.argv[2], sys.argv[3], sys.argv[4]
        milestones = [(tag, sha, bin_path, True)]
        only = {tag}
    elif len(sys.argv) > 1:
        only = set(sys.argv[1:])

    for tag, sha, bin_path, has_fp8 in milestones:
        if only and tag not in only:
            continue
        if tag in hist["entries"] and not only:
            print(f"[SKIP] {tag} already cached", flush=True)
            continue
        if not os.path.exists(bin_path):
            print(f"[MISS] {tag}: {bin_path}", flush=True)
            continue
        ts, iso = get_commit_ts(sha)
        print(f"=== Benchmarking {tag} ({sha} @ {iso}) ===", flush=True)
        entry = {"tag": tag, "sha": sha, "ts": ts, "iso": iso}
        if not has_fp8:
            print("  [baseline 16-bit]", flush=True)
            m = measure_bin(bin_path, [], paths)
            entry["ms_8b"] = m
            entry["ms_16b"] = m
        else:
            print("  [8-bit default]", flush=True)
            entry["ms_8b"] = measure_bin(bin_path, [], paths)
            print("  [16-bit --no-fp8]", flush=True)
            entry["ms_16b"] = measure_bin(bin_path, ["--no-fp8"], paths)
        hist["entries"][tag] = entry
        with open(HIST_PATH, "w") as f:
            json.dump(hist, f, indent=2)
        if "main" in hist["entries"] and tag != "main":
            base = hist["entries"]["main"]["ms_16b"]
            g8 = math.exp(sum(math.log(base[str(L)] / entry["ms_8b"][str(L)]) for L in SIZES) / len(SIZES))
            g16 = math.exp(sum(math.log(base[str(L)] / entry["ms_16b"][str(L)]) for L in SIZES) / len(SIZES))
            r261_8 = base["261"] / entry["ms_8b"]["261"]
            r261_16 = base["261"] / entry["ms_16b"]["261"]
            print(f"  => {tag}: {r261_8:.2f}x 8b, {r261_16:.2f}x 16b at 261 ({g8:.3f}x, {g16:.3f}x 7-len geomean)", flush=True)


if __name__ == "__main__":
    main()
