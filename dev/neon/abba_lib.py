import os, re, shutil, subprocess, sys, tempfile, time

def start_srv(bin_path, model, flags, extra_env=None):
    d = tempfile.mkdtemp(prefix='srv_')
    env = os.environ.copy()
    if extra_env: env.update(extra_env)
    cmd = [bin_path, f'--model={model}', f'--serve={d}'] + flags
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    t0 = time.time()
    buf = []
    while time.time() - t0 < 120:
        if p.poll() is not None:
            raise RuntimeError(f"Server died ({p.returncode}): {''.join(buf)}")
        line = p.stdout.readline()
        if line:
            buf.append(line)
            if 'serving' in line.lower():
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
    time.sleep(0.3)
    shutil.rmtree(d, ignore_errors=True)

def call_srv(bin_path, d, job, seed=1):
    out_d = tempfile.mkdtemp(prefix='cli_')
    try:
        cmd = [bin_path, f'--server={d}', f'--job={job}', '--recycles=10', '--samples=5', f'--seed={seed}', f'--out={out_d}/out']
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"Client err {r.returncode}: {r.stdout[-500:]}")
        txt = r.stdout
        m_tot = re.search(r'total\s+([0-9.]+)\s*ms', txt)
        tot = float(m_tot.group(1)) if m_tot else float(re.findall(r'([0-9.]+)\s*ms', txt)[-1])
        m_tr = re.search(r'trunk\s+([0-9.]+)\s*ms', txt)
        m_df = re.search(r'diff(?:usion)?\s+([0-9.]+)\s*ms', txt)
        m_pl = re.search(r'pLDDT[ =]+([0-9.]+)', txt)
        return tot, (float(m_tr.group(1)) if m_tr else 0.0), (float(m_df.group(1)) if m_df else 0.0), (float(m_pl.group(1)) if m_pl else 0.0)
    finally:
        shutil.rmtree(out_d, ignore_errors=True)

def abba(label, model, job, flags, binA, binB, envA=None, envB=None, n_meas=2, single_srv=False):
    if single_srv:
        # Run 1 server at a time (avoids dual-server VRAM pressure on OpenDDE 522+)
        resA, resB = [], []
        for tag in (['A', 'B', 'B', 'A'] if n_meas == 2 else ['A', 'B']):
            binp, env = (binA, envA) if tag == 'A' else (binB, envB)
            p, d = start_srv(binp, model, flags, env)
            try:
                call_srv(binp, d, job)  # warm
                val = call_srv(binp, d, job)
                if tag == 'A': resA.append(val)
                else:          resB.append(val)
            finally:
                stop_srv(p, d)
    else:
        pA, dA = start_srv(binA, model, flags, envA)
        pB, dB = start_srv(binB, model, flags, envB)
        try:
            call_srv(binA, dA, job)
            call_srv(binB, dB, job)
            resA, resB = [], []
            order = ['A', 'B', 'B', 'A'] if n_meas == 2 else ['A', 'B', 'B', 'A', 'A', 'B']
            for tag in order:
                if tag == 'A': resA.append(call_srv(binA, dA, job))
                else:          resB.append(call_srv(binB, dB, job))
        finally:
            stop_srv(pA, dA)
            stop_srv(pB, dB)
    mA = sum(x[0] for x in resA) / len(resA)
    mB = sum(x[0] for x in resB) / len(resB)
    trA = sum(x[1] for x in resA) / len(resA)
    trB = sum(x[1] for x in resB) / len(resB)
    dfA = sum(x[2] for x in resA) / len(resA)
    dfB = sum(x[2] for x in resB) / len(resB)
    print(f"{label:36s}: {mA:8.1f} -> {mB:8.1f} ({mB-mA:+7.1f} ms) | tr {trB-trA:+7.1f} df {dfB-dfA:+6.1f} | pLDDT {resA[0][3]:.2f}->{resB[0][3]:.2f}", flush=True)

