# -*- coding: utf-8 -*-
# gen_abb_tprune_patch.py — α-B&B 가지치기 문턱을 max(incumbent + tol, target) 으로 올리는 재정의 파일 abb_tprune_patch.jl 을 만든다
#   (2026-11-30, 지리 14 S = 20 인증 병목 실험용. 저장소 파일은 고치지 않음).
#   근거: oracle 의 할 일은 "V(x̄) ≤ τ 인증" 또는 "V > τ 인 α 찾기" 다. 상한 ≤ τ 인 노드는 어느 쪽에도 쓸모가 없으므로 버려도 된다 (결정 문제의 objective cutoff).
#     저장소 판은 target 을 종료 판정에만 쓰고, 노드는 incumbent + rel_gap·|incumbent| 아래에서만 버린다. 지리 14 의 마지막 x* 에서 문턱은 −2836.62 (incumbent −2839.00),
#     4~9 번째 호출은 −2842.4 (incumbent −2844.8) 이고 τ = −2834.54 라, 상한이 그 띠에 든 노드도 dive·α̂ 평가·DD 를 받았다.
#   유효성: 버린 노드의 상한은 pruned_ub 에 남으므로 돌려주는 UB = max(LB, 열린 노드, pruned_ub) 는 그대로 V(x̄) 의 상한이다 (버린 상자의 상한 ≤ τ).
#     이어 풀기에서 τ 가 내려가면 (더 엄격) 그 상자들이 pruned_ub 로 상한을 붙잡아 인증을 못 할 수 있다 (틀리지는 않음). 실험실은 τ 고정.
# 사용: python gen_abb_tprune_patch.py → abb_tprune_patch.jl. orcl_replay.jl·ccgbp.jl·orcl_chain.jl 은 ABB_PATCH 로. 인자 tprune (기본 true) 로 끔.
import os
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, '..', '..', 'nonzero_sum')

def rep(txt, a, b, cnt=1):
    n = txt.count(a)
    if n != cnt:
        raise SystemExit(f'count {n} != {cnt}: {a[:90]!r}')
    return txt.replace(a, b)

L = open(os.path.join(root, 'nz_alpha_bnb_dr.jl'), encoding='utf-8').read().split('\n')
s = next(i for i, l in enumerate(L) if l.startswith('function nz_alpha_bnb_dr(nd::NZData, x̄;'))
e = max(i for i, l in enumerate(L) if l == 'end')
body = '\n'.join(L[s:e + 1])
body = rep(body, '                         corner_reuse::Bool=true, ev_adapt::Bool=true, ev_warm::Int=300, ev_probe::Int=10,\n',
           '                         corner_reuse::Bool=true, ev_adapt::Bool=true, ev_warm::Int=300, ev_probe::Int=10,\n'
           '                         tprune::Bool=true,   # 패치 (abb_tprune): 가지치기 문턱 = max(incumbent + tol, target)\n')
body = rep(body, '    tol(v) = rel_gap * (isfinite(v) ? max(1.0, abs(v)) : 1.0)\n',
           '    tol(v) = rel_gap * (isfinite(v) ? max(1.0, abs(v)) : 1.0)\n'
           '    pthr() = (tprune && target !== nothing) ? max(LB[] + tol(LB[]), target) : LB[] + tol(LB[])   # 패치 (abb_tprune)\n'
           '    n_tpr = Threads.Atomic{Int}(0)       # 패치 (abb_tprune): incumbent 문턱으로는 못 버리고 target 으로 버린 노드 (LP 를 푼 뒤 + 꺼낼 때)\n'
           '    tpr_only(z) = z > LB[] + tol(LB[]) && z <= pthr()\n')
body = rep(body, 'LB[] + tol(LB[])', 'pthr()', 12 + 3)   # 위에서 넣은 pthr 정의 (2 개)·tpr_only (1 개) 포함 → 아래에서 되돌림
body = rep(body, '    pthr() = (tprune && target !== nothing) ? max(pthr(), target) : pthr()   # 패치 (abb_tprune)\n',
           '    pthr() = (tprune && target !== nothing) ? max(LB[] + tol(LB[]), target) : LB[] + tol(LB[])   # 패치 (abb_tprune)\n')
body = rep(body, '    tpr_only(z) = z > pthr() && z <= pthr()\n', '    tpr_only(z) = z > LB[] + tol(LB[]) && z <= pthr()\n')
body = rep(body, '            boxok(l) && ubp <= pthr() && (pruned_val = ubp)\n',
           '            boxok(l) && ubp <= pthr() && (pruned_val = ubp; tpr_only(ubp) && Threads.atomic_add!(n_tpr, 1))\n')
body = rep(body, '                    (!unfinished && !numfail && z <= pthr()) && (pruned_val = z)\n',
           '                    (!unfinished && !numfail && z <= pthr()) && (pruned_val = z; tpr_only(z) && Threads.atomic_add!(n_tpr, 1))\n')
body = rep(body, ':cbranch => n_cbranch[], :resp_fix =>', ':tprune => n_tpr[], :cbranch => n_cbranch[], :resp_fix =>')
hdr = ('# abb_tprune_patch.jl — gen_abb_tprune_patch.py 가 저장소 nonzero_sum/nz_alpha_bnb_dr.jl 에서 만든 재정의 (손으로 고치지 말 것).\n'
       '#   가지치기 문턱 = max(incumbent + tol, target). 결과 Dict 의 :tprune = target 으로만 버린 노드 수.\n')
open(os.path.join(here, 'abb_tprune_patch.jl'), 'w', encoding='utf-8').write(hdr + body + '\n')
print('abb_tprune_patch.jl 만듦')
