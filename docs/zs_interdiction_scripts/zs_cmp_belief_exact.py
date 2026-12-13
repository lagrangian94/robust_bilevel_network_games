# zs_cmp_belief_exact.py — 2026-12-14 (결정 0A·8A): zero-sum 가치 실험 main3 의 Belief-DR 결정 (국소 탐색, dec_*.csv 의 who = B<r>) 과
#   PC 정확 재풀이 (zs_belief_exact.sh, output/zs_belief, Ours, 허용오차 0.5%) 의 x* 를 맞댄다. zs_cmp_val_exact.py 의 Belief-DR 판.
#   사용: python zs_cmp_belief_exact.py <main3 폴더> <output/zs_belief 폴더>
import csv, glob, re, collections, sys, os
dec = {}
for f in glob.glob(sys.argv[1] + '/dec_*.csv'):
    for row in csv.DictReader(open(f)):
        dec[(row['net'], int(row['seed']), row['who'])] = (row['x'], float(row['Vq']))
ex = {}
for f in glob.glob(sys.argv[2] + '/zs_*_belief_abb.log'):
    m = re.match(r'zs_(.+)_s(\d+)_g2_S10_r(0\.\d)_belief_abb\.log$', os.path.basename(f))
    for l in open(f, encoding='utf-8', errors='replace'):
        if l.startswith('RESULT'):
            st = re.search(r'status=(\S+)', l).group(1); x = re.search(r'x=\{([^}]*)\}', l).group(1)
            lb = float(re.search(r' LB=(\S+)', l).group(1)); ub = float(re.search(r' UB=(\S+)', l).group(1))
            ex[(m.group(1), int(m.group(2)), m.group(3))] = (st, x, lb, ub)
norm = lambda x: ';'.join(sorted(x.split(';'), key=int)) if x else ''
tot = same = 0; worse = []; unk = []; noex = []; gaps = collections.defaultdict(list)
for (net, s, r), (st, x, lb, ub) in sorted(ex.items()):
    if st != 'Optimal':
        noex.append((net, s, r, st)); continue
    xl, vq = dec[(net, s, 'B' + r)]
    tot += 1
    if norm(xl) == norm(x):
        same += 1; gaps[(net, r)].append((lb - vq) / lb * 100)
    elif vq > ub * 1.005:
        worse.append((net, s, r, xl, vq, x, lb, ub))
    else:
        unk.append((net, s, r, xl, vq, x, lb, ub))
print('정확 결정 Optimal (인스턴스, r):', tot, ' 국소 탐색 결정과 같음:', same)
print('국소 탐색 x 가 확실히 나쁨 (Vq > UB·1.005):', len(worse))
for w in worse: print('  ', w)
print('다르지만 판정 불가 (Vq <= UB·1.005):', len(unk))
for w in unk: print('  ', w)
print('Optimal 아님:', noex)
print('같은 x 에서 (LB − Vq)/LB %')
for k, g in sorted(gaps.items()):
    g.sort(); print(f'  {k[0]:12s} r {k[1]} n={len(g)}: 최소 {g[0]:.2f} 중앙 {g[len(g)//2]:.2f} 최대 {g[-1]:.2f}')
