import csv, glob, re, collections, sys
dec = {}
for f in glob.glob(sys.argv[1] + '/dec_*.csv'):
    for row in csv.DictReader(open(f)):
        dec[(row['net'], int(row['seed']), row['who'])] = (row['x'], float(row['Vq']))
ex = collections.defaultdict(dict)
for l in open(sys.argv[2]):
    p = l.split()
    m = re.match(r'zs_(.+)_s(\d+)_g2_S10_r(0\.\d)_(abb|bd|grb)', p[0])
    if not m or p[1] == 'NORESULT':
        continue
    net, s, r, meth = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    ex[(net, s, r)][meth] = (p[1], p[2], float(p[3]), float(p[4]))
norm = lambda x: ';'.join(sorted(x.split(';'), key=int)) if x else ''
tot = same = 0; worse = []; unk = []; noex = []
for (net, s, r), d in sorted(ex.items()):
    opt = {m: v for m, v in d.items() if v[0] == 'Optimal'}
    if not opt:
        noex.append((net, s, r)); continue
    xs = {norm(v[1]) for v in opt.values()}
    ub = min(v[3] for v in opt.values())
    lb = max(v[2] for v in opt.values())
    xl, vq = dec[(net, s, 'C' + r)]
    tot += 1
    if norm(xl) in xs:
        same += 1
    elif vq > ub * 1.005:
        worse.append((net, s, r, xl, vq, sorted(xs), lb, ub))
    else:
        unk.append((net, s, r, xl, vq, sorted(xs), lb, ub))
print('정확 결정이 있는 (인스턴스, r):', tot, ' 국소 탐색 결정과 같음:', same)
print('국소 탐색 x 가 확실히 나쁨 (Vq > UB*·1.005):', len(worse))
for w in worse: print('  ', w)
print('다르지만 판정 불가 (Vq <= UB*·1.005):', len(unk))
for w in unk: print('  ', w)
print('세 방법 모두 미해결:', noex)
# 같은 x 에서 국소 탐색 값 Vq 와 정확 하한 LB 의 차 (Vq 가 하한이면 Vq <= UB)
gaps = collections.defaultdict(list)
for (net, s, r), d in ex.items():
    opt = {m: v for m, v in d.items() if v[0] == 'Optimal'}
    xl, vq = dec[(net, s, 'C' + r)]
    if not opt or norm(xl) not in {norm(v[1]) for v in opt.values()}: continue
    ub = min(v[3] for v in opt.values()); lb = max(v[2] for v in opt.values())
    gaps[net].append((lb - vq) / lb * 100)
for net, g in sorted(gaps.items()):
    g.sort(); print(f'{net:12s} n={len(g)} (LB-Vq)/LB %: 최소 {g[0]:.2f} 중앙 {g[len(g)//2]:.2f} 최대 {g[-1]:.2f}')
