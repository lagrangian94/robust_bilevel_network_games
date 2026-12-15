"""같은 x̄ 에서 B&P oracle 두 개 (abb = α-B&B, grb = Gurobi Ω) 비교 (2026-12-15, md 11.45).
입력: orcl_rows.tsv (서버에서 orcl_rows.sh 로 뽑은 oracle 호출 한 줄씩:
      그룹, 로그 이름, x, V 하한 lo, V 상한 hi, t0, 목표, 시간, 호출 상한, 풀이기, 노드, abb 는 이완 시간 / grb 는 Gurobi 상태)
출력: (1) 그룹·풀이기별 호출 결과, (2) 같은 (인스턴스, x) 짝의 시간 비·노드, (3) 노드당 비용,
      (4) 상한에 걸린 호출을 '위반 해를 못 찾음' (하한 쪽) / '상한을 못 내림' 으로 나눔 (참값 구간은 모든 호출의 lo 최대·hi 최소)
사용: python -I orcl_compare.py [orcl_rows.tsv]
"""
import csv, collections, math, statistics as st, sys
sys.stdout.reconfigure(encoding='utf-8')
fn = sys.argv[1] if len(sys.argv) > 1 else 'orcl_rows.tsv'
GROUPS = ['zs_g2', 'zs_g3S10', 'zs_g3S20', 'p2', 'lad10']
rows = []
for r in csv.reader(open(fn, encoding='utf-8'), delimiter='\t'):
    if len(r) < 12: continue
    g, f, x, lo, hi, t0, tg, tm, cap, sv, n, ex = r
    try:
        lo, hi, t0, tg, tm, cap, n = map(float, (lo, hi, t0, tg, tm, cap, n))
    except ValueError:
        continue
    sc = max(1.0, abs(tg))
    cert = hi <= tg + 1e-9 * sc
    viol = (not cert) and lo >= tg - 1e-9 * sc
    capd = (not cert) and (not viol) and tm >= cap - 2
    rows.append(dict(g=g, inst=f.rsplit('_', 1)[0], x=x, lo=lo, hi=hi, tg=tg, tm=tm, cap=cap, sv=sv, n=n, ex=ex,
                     cert=cert, viol=viol, capd=capd, sc=sc))
med = lambda v: st.median(v) if v else float('nan')

print('(1) 그룹 풀이기 | 호출 인증 위반찾음 상한걸림 | 시간 중앙·90% | 노드 중앙 | 상한 걸린 호출의 (hi − 목표)/|목표| 중앙 %')
for G in GROUPS:
    for SV in ('abb', 'grb'):
        R = [r for r in rows if r['g'] == G and r['sv'] == SV]
        if not R: continue
        ts = sorted(r['tm'] for r in R)
        print(f"{G:9s} {SV} | {len(R):4d} {sum(r['cert'] for r in R):4d} {sum(r['viol'] for r in R):4d} {sum(r['capd'] for r in R):4d} | "
              f"{med(ts):5.0f} {ts[int(0.9 * (len(ts) - 1))]:5.0f} | {med([r['n'] for r in R]):8.0f} | "
              f"{med([(r['hi'] - r['tg']) / r['sc'] * 100 for r in R if r['capd']]):5.2f}")

print('\n(2) 같은 (인스턴스, x) 짝: 풀이기마다 그 점의 첫 호출')
for G in GROUPS:
    A, B = {}, {}
    for r in rows:
        if r['g'] != G: continue
        (A if r['sv'] == 'abb' else B).setdefault((r['inst'], r['x']), r)
    K = [k for k in A if k in B]
    if not K: continue
    gm = math.exp(sum(math.log((A[k]['tm'] + 1) / (B[k]['tm'] + 1)) for k in K) / len(K))
    print(f"{G:9s} 짝 {len(K):3d} | 시간 비 abb/grb 기하평균 {gm:5.2f} | abb 가 빠른 짝 {sum(A[k]['tm'] < B[k]['tm'] for k in K):3d} | "
          f"상한 걸림 abb {sum(A[k]['capd'] for k in K):3d} grb {sum(B[k]['capd'] for k in K):3d} | "
          f"노드 중앙 abb {med([A[k]['n'] for k in K]):.0f} grb {med([B[k]['n'] for k in K]):.0f}")

print('\n(3) 노드당 비용 (노드 50 개 이상 호출): abb = 이완 LP worker 초 / 노드, grb = 시간 × 16 스레드 / 노드')
for G in GROUPS:
    a = [float(r['ex']) / r['n'] for r in rows if r['g'] == G and r['sv'] == 'abb' and r['n'] >= 50]
    b = [r['tm'] * 16 / r['n'] for r in rows if r['g'] == G and r['sv'] == 'grb' and r['n'] >= 50]
    if a and b:
        print(f"{G:9s} abb {med(a):.3f} (호출 {len(a)}) | grb {med(b):.4f} (호출 {len(b)})")

print('\n(4) 상한에 걸린 호출 (서로 다른 (인스턴스, x)): P = 위반 belief 가 있는데 못 찾음, B = 인증 가능한데 상한 못 내림, ? = 판정 못 함')
V = collections.defaultdict(lambda: [-1e18, 1e18])
for r in rows:
    v = V[(r['inst'], r['x'])]; v[0] = max(v[0], r['lo']); v[1] = min(v[1], r['hi'])
for G in GROUPS:
    for SV in ('abb', 'grb'):
        c = collections.Counter(); seen = set(); det = []
        for r in rows:
            if r['g'] != G or r['sv'] != SV or not r['capd']: continue
            k = (r['inst'], r['x'])
            if k in seen: continue
            seen.add(k); vl, vh = V[k]
            cls = 'P' if vl >= r['tg'] - 1e-9 * r['sc'] else ('B' if vh <= r['tg'] + 1e-9 * r['sc'] else '?')
            c[cls] += 1
            det.append(f"  {cls} {r['inst']} {r['x']} {SV} [{r['lo']}, {r['hi']}] 목표 {r['tg']} 참값 구간 [{vl}, {vh}]")
        if c:
            print(f"{G:9s} {SV} P {c['P']} B {c['B']} ? {c['?']}")
            if G == 'zs_g2' or (G == 'zs_g3S20' and SV == 'abb'):
                print('\n'.join(det))
