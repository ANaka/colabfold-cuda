import math, os, sys, glob

def read_ca(path):
    xyz, bfac = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                bfac.append(float(line[60:66]))
    return xyz, bfac

def kabsch_rmsd(P, Q):
    n = len(P)
    cx = sum(p[0] for p in P)/n; cy = sum(p[1] for p in P)/n; cz = sum(p[2] for p in P)/n
    dx = sum(q[0] for q in Q)/n; dy = sum(q[1] for q in Q)/n; dz = sum(q[2] for q in Q)/n
    S = [[0.0]*3 for _ in range(3)]
    e0 = 0.0
    for (px,py,pz), (qx,qy,qz) in zip(P, Q):
        x0,y0,z0 = px-cx, py-cy, pz-cz
        x1,y1,z1 = qx-dx, qy-dy, qz-dz
        e0 += x0*x0+y0*y0+z0*z0 + x1*x1+y1*y1+z1*z1
        S[0][0]+=x0*x1; S[0][1]+=x0*y1; S[0][2]+=x0*z1
        S[1][0]+=y0*x1; S[1][1]+=y0*y1; S[1][2]+=y0*z1
        S[2][0]+=z0*x1; S[2][1]+=z0*y1; S[2][2]+=z0*z1
    # Horn 4x4 symmetric matrix N
    Sxx,Sxy,Sxz = S[0]; Syx,Syy,Syz = S[1]; Szx,Szy,Szz = S[2]
    M = [
        [Sxx+Syy+Szz, Syz-Szy, Szx-Sxz, Sxy-Syx],
        [Syz-Szy, Sxx-Syy-Szz, Sxy+Syx, Szx+Sxz],
        [Szx-Sxz, Sxy+Syx, -Sxx+Syy-Szz, Syz+Szy],
        [Sxy-Syx, Szx+Sxz, Syz+Szy, -Sxx-Syy+Szz],
    ]
    # Jacobi eigenvalues of 4x4 symmetric matrix
    for _ in range(50):
        p, q, mx = 0, 1, 0.0
        for i in range(4):
            for j in range(i+1, 4):
                if abs(M[i][j]) > mx: mx = abs(M[i][j]); p, q = i, j
        if mx < 1e-12: break
        tau = (M[q][q] - M[p][p]) / (2.0 * M[p][q])
        t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau*tau))) * (1.0 if tau >= 0 else -1.0)
        c = 1.0 / math.sqrt(1.0 + t*t); s = t * c
        app, aqq, apq = M[p][p], M[q][q], M[p][q]
        M[p][p] = app - t*apq; M[q][q] = aqq + t*apq; M[p][q] = M[q][p] = 0.0
        for r in range(4):
            if r != p and r != q:
                arp, arq = M[r][p], M[r][q]
                M[r][p] = M[p][r] = c*arp - s*arq
                M[r][q] = M[q][r] = s*arp + c*arq
    lmax = max(M[i][i] for i in range(4))
    return math.sqrt(max(0.0, (e0 - 2.0 * lmax) / n))

def pct(v, p):
    s = sorted(v)
    k = (len(s) - 1) * p
    i = int(k)
    return s[i] + (k - i) * (s[min(i+1, len(s)-1)] - s[i])

def mann_whitney_greater(x, y):
    # One-sided Mann-Whitney U test (matches dev/seedspread.py)
    all_v = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    r_x = 0.0
    i = 0
    n1, n2 = len(x), len(y)
    tie_corr = 0.0
    while i < len(all_v):
        j = i
        while j < len(all_v) and all_v[j][0] == all_v[i][0]: j += 1
        avg_r = 0.5 * (i + 1 + j)
        t = j - i
        tie_corr += t*t*t - t
        for k in range(i, j):
            if all_v[k][1] == 0: r_x += avg_r
        i = j
    u = r_x - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    N = n1 + n2
    var = n1 * n2 / 12.0 * ((N + 1) - tie_corr / (N * (N - 1)))
    if var <= 0: return 1.0
    z = (u - mu - 0.5) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2.0))

work = sys.argv[1]
seeds = [int(s) for s in sys.argv[2].split(",")]
anchor = int(sys.argv[3])
# Locate files matching seedspread.py naming
def load_tag(tag, sd):
    pats = sorted(glob.glob(f"{work}/{tag}_seed{sd}*.pdb"))
    return [read_ca(p) for p in pats]

anc = load_tag("ref", anchor)[0]
ref = [x for sd in seeds for x in load_tag("ref", sd)]
new = [x for sd in seeds for x in load_tag("new", sd)]
d_ref = [kabsch_rmsd(x[0], anc[0]) for x in ref]
d_new = [kabsch_rmsd(x[0], anc[0]) for x in new]
pl_ref = [sum(x[1])/len(x[1]) for x in ref]
pl_new = [sum(x[1])/len(x[1]) for x in new]
mean = lambda v: sum(v)/len(v)
sd = lambda v: math.sqrt(sum((x-mean(v))**2 for x in v)/max(1, len(v)-1))
p = mann_whitney_greater(d_new, d_ref)
dpl = mean(pl_new) - mean(pl_ref)
se = math.sqrt(sd(pl_new)**2/len(pl_new) + sd(pl_ref)**2/len(pl_ref))
c1 = p >= 0.05
c2 = pct(d_new, 0.5) <= pct(d_ref, 0.9)
c3 = dpl >= -1.0
print(f"seed-spread ({work}): {len(anc[0])} CA, {len(seeds)} seeds, {len(new)} structures, anchor {anchor}")
print(f"  ref: median {pct(d_ref,0.5):.3f} mean {mean(d_ref):.3f} p10 {pct(d_ref,0.1):.3f} p90 {pct(d_ref,0.9):.3f} max {max(d_ref):.3f} A | pLDDT {mean(pl_ref):.2f} (sd {sd(pl_ref):.2f})")
print(f"  new: median {pct(d_new,0.5):.3f} mean {mean(d_new):.3f} p10 {pct(d_new,0.1):.3f} p90 {pct(d_new,0.9):.3f} max {max(d_new):.3f} A | pLDDT {mean(pl_new):.2f} (sd {sd(pl_new):.2f})")
print(f"  1. MW p = {p:.3f} (>= 0.05): {'ok' if c1 else 'FAIL'}")
print(f"  2. new med {pct(d_new,0.5):.3f} <= ref p90 {pct(d_ref,0.9):.3f}: {'ok' if c2 else 'FAIL'}")
print(f"  3. pLDDT delta = {dpl:+.2f} +- {2*se:.2f} (allowed -1.00): {'ok' if c3 else 'FAIL'}")
print("PASS" if (c1 and c2 and c3) else "FAIL")
