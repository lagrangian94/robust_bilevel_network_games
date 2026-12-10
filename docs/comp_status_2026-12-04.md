# 계산 성능 실험 현황 (2026-12-04 17:00 기준, 22:30 에 7 절 더함)

새 세션이 이어받기 위한 문서다. 사용자 요청: "지금까지 상황 엠디에 넣어바".
계획의 배경 (Sadana–Delage 표 구조, v2 계획) 은 `docs/final_computational_plan_2026-12-04.md`, 판별 세부는 `docs/nz_ccg_bnp_2026-11-23.md` 11.44 절 (입지) 과 `docs/zs_ccg_bnp_2026-11-28.md` 9 절 (zero-sum) 에 있다.

## 1. 오늘의 사용자 결정 (순서대로)

| 결정 | 내용 |
|---|---|
| 스레드 | 판마다 다른 스레드 수는 그대로 두고 원고에 밝힌다. 원고의 기계 문장은 고쳤다 (9950X 16 코어 128 GB, 5900X 12 코어 32 GB) |
| 표 틀 | Sadana–Delage 식. 반지름을 표의 열·행으로 넣고 δ·β 민감도 표 (`tab:loc-sens`) 는 뺀다 |
| 원고 1 단계 | 6 절 머리·방법 문단·입지 계산 성능 소절·`tab:loc-comp` 를 있는 결과로 고침 (paper 저장소 33df840, GitHub push) |
| 반지름 | 입지 S = 10 은 r = 0.1·0.2·0.3 모두, S = 20 은 r = 0.2 만 |
| 입지 세 방법 | r = 0.1·0.3 에서 Ours·Ours+G·Benders 를 돌린다 |
| r = 0.2 Ours | 기존 판 (11-29 하한 수정 전 코드, 두 줄 동시 16 스레드) 대신 같은 조건으로 다시 ("큐 뒤에 돌려") |
| 시드 | 수요 난수는 `MersenneTwister(hash((4242, seed)))` 라 시드 하나 안에서 15 지리가 같은 Z·E 를 쓴다. 사용자: "먼상관이야, 수요시드 여러개 주면 되는 거". 다시 제기하지 말 것 → Ours 만 시드 2 추가 |
| zero-sum | 반지름 세 값으로 ("반지름 세 값"), 가치 실험 50 개 인스턴스, 상자 켬. "둘 다 진행" |
| 기계 | **시간을 재는 판은 기계마다 한 번에 한 판** ("서버에선 하나씩만 풀어야지"). 동시에 돌던 판은 `_overlap` 으로 빼고 다시 돈다 |
| 같은 기계 | **원고 계산 표는 모두 서버 한 대에서** ("애초에 이 PC 로 돌리면 안 되지, 실험은 같은 머신에서 돌려야 되는데", 22:00). zero-sum 큐를 PC 에서 멈추고 서버로 옮김 (7 절) |
| 빼 둔 것 | 가치 절 국소 탐색 인증 (계획 v2 의 T-C) 은 "일단 빼고" |

## 2. 원고 표 틀 (v3)

방법: Ours = Algorithm alg:ccg (B&P, α-B&B oracle), Ours+G = 같은 B&P 에 Gurobi Ω oracle, Benders = Algorithm alg:benders (α-B&B oracle). 칸 = 푼 개수와 SGM (shift 10, 못 푼 판은 제한 시간으로 계산). 허용오차 0.5%.

**표 1 입지 (`tab:loc-comp`, 서버).** 설정 coupled, δ = r/3, 상자, β = 0.4, λᵁ = 10⁴.

| 행 | \|X\| | S | r | 제한 | Ours | Ours+G | Benders |
|---|---|---|---|---|---|---|---|
| 무작위 (3, 2) 10 개 | 16 | 10 | 0.2 | 600 | 10/10, 62 | 6/10, 310 | 8/10, 245 |
| 무작위 (2, 3) 10 개 | 64 | 10 | 0.2 | 600 | 10/10, 97 | 7/10, 202 | 5/10, 307 |
| 지리 15 | 8,464 | 10 | 0.1 | 3,600 | 시드 1: 15/15, 319 / 시드 2: 대기 | 도는 중 | 대기 |
| 지리 15 | 8,464 | 10 | 0.2 | 3,600 | 재실행 대기 (옛 판 15/15, 860) / 시드 2: 대기 | 1/15, 3,511 | 0/15, 3,600 |
| 지리 15 | 8,464 | 10 | 0.3 | 3,600 | 시드 1: 14/15, 780 / 시드 2: 대기 | 대기 | 대기 |
| 지리 15 × 시드 1·2 | 8,464 | 20 | 0.2 | 7,200 | 27/30, 2,380 | -- | -- |

- Ours+G·Benders 는 시드 1 만 (15 개). 칸마다 인스턴스 수를 각주로.
- 무작위 행은 이 PC 12 스레드 (md 11.42). Benders r = 0.2 칸은 지리 2~6 이 1,800 s 판, 지리 1 은 오류 (모두 상한 없음이라 0/15 는 안 바뀐다고 봄, 각주).
- 지리 r = 0.3 의 못 푼 하나 (지리 10, 간격 0.713%) 는 oracle 인증 병목 (같은 x 에 oracle 6 번 3,452 s). S = 20 의 TL 지리 2·14 와 같은 모양.
- 지리 인스턴스는 가치 실험과 지리는 같고 시나리오 추출이 다르다 (Julia 1.11 해시 고정판 `loc_tkp_s20.jl`). 원고 빨간 메모로 남아 있음.

**표 2 zero-sum (`tab:computational`, 서버. 22:00 에 PC 에서 옮김, 7 절).** 집합 = 가치 실험 main3 (TV ε̂ = ε̃ = r ∩ 상자 r/√S, δ = r/3, β = 0.4), λᵁ = 10⁴, TL 3,600 s.

| 행 | γ | S | r | 인스턴스 | 방법 | 상태 |
|---|---|---|---|---|---|---|
| 주 표 | 2 | 10 | 0.1·0.2·0.3 | 다섯 망 × 시드 42·1~9 (가치 실험 50 개) | 세 방법 | 서버 입지 큐 뒤 대기 (PC 예비 판: Ours r = 0.1 50/50 Optimal) |
| 크기 1 | 3 | 10 | 0.2 | 다섯 망 × 시드 42·1~4 | 세 방법 | 대기 |
| 크기 2 | 3 | 20 | 0.2 | 다섯 망 × 시드 42·1~4 | Ours | 대기 |

- **zero-sum Benders 구현을 바꿨다.** 예전 판 (true_dro, min-cut VI, λᵁ = 10) 에는 상자가 없어서, 입지와 같은 `nz_belief_menu_benders` (`run_zs_bd.jl`, oracle nz_alpha_bnb, 반응 프리솔브 끔) 로 돌린다. 원고에 밝힐 것.
- 상자 시험 (grid5x5 s42 r 0.3, 상자 없으면 35.99): Ours {28;33} [33.97, 34.14] 57 s, Ours+G 같음 36 s, Benders {27;28} [34.01, 34.14] 129 s, 가치 실험 {27;28} 34.01. Abilene s1 r 0.2 Ours {15;26} 10.207 = 가치 실험.
- 예전 zero-sum 계산 판 (ε = 0.3, δ = 0.1, 상자 없음: γ = 2 B&P 24/25·Benders 22/25, γ = 3 S = 10 25/24/19, γ = 3 S = 20 20/—/17) 은 이 표에 쓰지 않는다.

## 3. 돌고 있는 큐

**서버 cykim (`~/rbng_runs`, 한 번에 한 판).** 대기 실행이 PID 로 줄줄이 이어져 있다 (앞 PID 가 끝나면 다음 시작).

| 순서 | 내용 | PID / 기록 | 예상 끝 |
|---|---|---|---|
| 1 | grb 시드 1 r 0.1·0.3 (16 스레드, 지금 g9 r 0.1, 8 판 끝) | chain 163458, `radq/lane_grb.out`, `radq_chain.out` | 12-05 오후 |
| 2 | Ours r = 0.2 시드 1, 15 판 (12 스레드) | 2310084, `radq_r02_wait.out`, `radq/lane_abb_r02.out` | 12-05 밤 |
| 3 | Ours 시드 2, r 0.1·0.2·0.3, 45 판 | 3042530, `radq_s2_wait.out`, `radq/lane_abb_s2.out` | 12-06 아침 |
| 4 | Benders 시드 1 r 0.1·0.3, 30 판 (12 스레드, workers 11) | 3247460, `radq_tail_wait.out`, `radq/lane_bd.out` | 12-07 오후 |
| 5 | 겹쳤던 grb g1~g7 r 0.1 재실행 | 같은 3247460, `radq/lane_grb_rerun.out` | 12-07 밤 |
| 6 | 겹쳤던 grb g8 r 0.1 재실행 | 3253756, `radq_g8_wait.out`, `radq/lane_grb_rerun_g8.out` | 12-07 밤 |

- 오늘 08:33~16:05 에 grb 와 bd 를 동시에 돌렸다 (부하 평균 약 23). 겹친 판: bd g1~g7 r 0.1 (모두 TL·상한 없음, `_overlap`), bd g8 (도중에 멈춤, `_killed`), grb g1~g8 r 0.1 (g4 만 Optimal 2,243 s, 나머지 TL 간격 3~9%). grb g1~g8 의 로그는 재실행 직전에 `_overlap` 으로 옮겨진다.
- 큐 스크립트: 서버 `srv_rad_s10_queue.sh` (지금 도는 grb 줄이 읽는 중, **덮어쓰지 말 것**), `srv_rad_s10_queue_seed.sh` (= 저장소 `docs/nz_ccg_bnp_scripts/srv_rad_s10_queue.sh` 최신판, SEED 인자). 코드: abb·grb = `wt_orc` c62dccf, bd = `wt_s20` f24e730.
- **pkill -f 주의:** 대기 실행의 명령줄에 스크립트 이름이 들어 있어 `pkill -f "srv_rad_s10_queue.sh bd"` 같은 패턴이 대기 실행과 ssh 셸까지 죽인다. PID 로 죽이거나 `[s]rv_...` 패턴을 쓸 것.

**서버 7 번 (zero-sum, 22:30 에 걸어 둠).** 대기 3556301 이 PID 3253756 이 끝나고 내 Julia 가 없을 때 `srv_zs_rad_queue.sh all` (abb → grb → bd 차례로) 을 시작한다. 기록 `~/rbng_runs/zs_rad/zs_rad_chain.out`, `lane_{abb,grb,bd}.out`. 코드 = worktree `wt_zs` (b35f87c).

**이 PC.** 도는 판 없음. zero-sum 줄은 22:00 에 멈췄다 (7 절). `output/zs_rad` 의 판은 예비 판으로만 쓴다.

**현황 확인 명령.**

```
ssh swkim@141.223.44.122 'grep -h "^== " ~/rbng_runs/radq/lane_*.out ~/rbng_runs/zs_rad/lane_*.out | tail; pgrep -af "[k]ill -0"'
```

로그를 저장소에 옮길 때는 라이선스 줄 (`WLS|LicenseID|registered to|^Set parameter|^Academic`) 을 지운다.

## 4. 남은 일

1. 결과가 오면 md 11.44 (입지)·zs 문서 9 절에 표로 적고, 원고 `tab:loc-comp` 를 반지름 행으로 바꾼다 (Ours 칸은 시드 1·2 합쳐 30 개).
2. 원고 2 단계: zero-sum 계산 소절 (`tab:computational` 를 세 방법 × 반지름 행으로, exp-setup 의 빨간 메모 "ε̂ = ε̃ = 0.3", 표 앞 문단의 반복 수·belief cut 열 약속 정리, Benders 구현 교체 각주).
3. 원고 빨간 메모들: 실행 조건 (이제 기계마다 한 번에 한 판), 무작위 설정 생성기 상수, 시나리오 추출이 가치 실험과 다름, θᵁ 값, λᵁ 사후 인증 (안 돌림).
4. 원고 가치 문단의 |X| = 8,463 과 새 표의 8,464 (빈 결정 포함) 불일치는 사용자에게 알렸고 안 고쳤다 (가치 절은 다른 세션 몫).
5. 미결: Abilene s1 γ = 3 grb 오류 (belief 생성기 LP INFEASIBLE, 원인 안 봄. zero-sum 크기 1 행에서 다시 날 수 있음), 계획 v2 의 C1~C3 (Benders 프리솔브 시간 제한, max_iter 기본 500, grb ObjectiveBound 오류) 는 무작위 행을 다시 돌릴 때만 필요.
6. 진단 기록 `orcl_calls_g*_S10.jls` 는 이름에 반지름이 없어 r = 0.3 판이 r = 0.1 판을 덮었다 (결과에는 영향 없음).

## 5. 오늘의 커밋

| 저장소 | 커밋 | 내용 |
|---|---|---|
| main | 44ffb30, bdbe5f7 | 계획 v1·v2 (`final_computational_plan_2026-12-04.md`) |
| paper | 33df840 | 원고 1 단계 (6 절 머리·방법·입지 계산 소절·`tab:loc-comp`) |
| main | 72e3cfc | 입지 반지름 큐 스크립트 |
| main | eb15196, fd02fb4 | md 11.44 Ours r 0.1·0.3 결과, r 0.2 재실행 대기 |
| main | 289dee4 | 입지 시드 인자, zero-sum 상자 (`gen_zs.py` ZBOX), `run_zs_bd.jl`, `zs_rad_queue.sh`, 상자 시험 |
| main | 2d9c8e5 | 기계마다 한 번에 한 판으로 바꾼 기록 |
| main | 4ba73ee | 이 현황 문서, 서버 grb g8 r 0.1 재실행 대기 |
| main | 88db5ce, 19ee82b | 실험 규칙 문서 `docs/experiment_rules.md` (OR 논문 원칙 A, 지금 빈 곳 B, 운영 규칙 C) |

## 6. 12-04 저녁에 더한 것

- **실험 규칙 문서** `docs/experiment_rules.md`. 사용자 "실험 돌릴 때 지켜야 할 규칙", "OR 논문 실험 맥락에서". A = OR 계산 실험 원칙 12 개 (Crowder–Dembo–Mulvey 1979, Barr 등 1995, Johnson 2002, Dolan–Moré 2002, Sadana–Delage 2023), B = 지금 실험의 빈 곳 8 개, C = 운영 규칙 36 개. 새 세션은 실험 전에 이것도 읽을 것.
- **결정: 일반 솔버 비교는 작은 인스턴스만** (사용자 "그건 작은 인스턴스만 ㅇㅇ", 규칙 문서 B4). Sadana 의 Table 5 처럼 무작위 입지 L4 (|X| 16)·L3 (|X| 64) 시드 1~10, S = 10, r = 0.2, TL 600 s 에서 두 판을 더한다.

| 더할 방법 | 뜻 | 구현 | 상태 |
|---|---|---|---|
| Benders + Gurobi oracle | 알고리즘 × oracle 2×2 의 빈 칸 (belief cut 켬, 예전 BD-G 는 belief cut 없음) | `run_loc_tkp_L.jl` 의 `LT_ORACLE=omega_grb` (있음) | 큐 전 |
| Gurobi 로 직접 | 범용 솔버 기준 | 후보: 값함수 정식화 (`nonzero_sum/lab_vf_form.jl`, S ≥ 5 에서 한계로 기록됨) 또는 BD-KKT (`nz_bd_kkt.jl`, Benders 안의 KKT 단일 수준 subproblem). 어느 것을 "직접" 으로 쓸지 정해야 함 | 정의 미정 |

  - 무작위 행은 이 PC 12 스레드에서 돌았으므로 같은 PC 에서, zero-sum 큐가 끝난 뒤 (12-07 무렵) 돌린다. 20 인스턴스 × 2 방법 × 600 s 이하라 길어야 약 7 시간.
  - 이 판들에 걸리는 코드 작업 (허락 필요, 계획 v2 의 C1~C3): Benders 반응 프리솔브에 시간 제한 없음 (L3 시드 7 이 600 s 제한에 30,001 s), `run_loc_tkp.jl` 의 `max_iter` 기본 500, Gurobi oracle 의 `ObjectiveBound` 읽기 오류 (L3 시드 3).

- **"Gurobi 로 직접" 은 빼기로 (사용자 "구로비로 직접 자체가 불가능한 거 아니었나").** 맞다. 우리 문제는 min_x V\*(x) 이고 V\*(x) 는 (리더 분포, belief, follower 반응) 에 대한 비볼록 최대화라, 안쪽 최대화를 쌍대로 바꿔 x 와 합친 단일 수준 모형을 만들 수 없다. Sadana 는 안쪽이 LP 라 단일 수준 쌍선형 모형이 있어서 Gurobi 와 비교할 수 있었다. 우리에게 범용 솔버가 들어갈 자리는 oracle (고정 x̄ 의 Ω) 뿐이고, 그것이 Ours+G 와 Benders + Gurobi oracle 이다. 그래서 더할 판은 **Benders + Gurobi oracle 하나** 다. 원고에는 "단일 수준 재정식이 없어 범용 솔버는 oracle 로만 비교한다" 고 적는다.
  - 값함수 정식화 (`lab_vf_form.jl`) 는 문제 전체가 아니라 **고정 x̄ 의 oracle 정식화**다. 연속 변수의 비볼록 쌍선형 모형 (곱 d_s·t_s, r_s·φ_s 의 2S 개) 이라 MIQP 가 아니다. `VF_REC = lattice` 를 켤 때만 recourse 쌍대를 이진 전개해 MIQCP 가 된다. 기록된 한계: S = 3 은 수 분에 풀지만 S = 5 는 600 s 에 간격 53%.
  - BD-KKT 도 Benders 안의 subproblem 을 KKT 로 바꾼 것이지 문제 전체를 한 번에 푸는 것이 아니다.
- **코드 작업 C1~C3 (사용자 "코드작업은 그렇게 하고", 구문 검사만 함, 실행 시험은 PC 가 빌 때).**
  - C1 `nonzero_sum/nz_root_tighten.jl`: `nz_response_presolve(...; time_limit=Inf)` 인자. 마감을 쌍대 범위 MIP (`_nz_dr_ranges`·`_nz_dr_dranges!` 의 deadline·mip_deadline) 와 좌표별 LP 에 걸고, 단계 사이에서 넘기면 그때까지의 고정만 돌려준다 (고정은 모두 유효). 네 번째 반환값 = 시간 제한으로 멈췄는지. 기본 Inf 는 예전과 같다. 마감은 루트 분리 LP 한 번만큼 넘칠 수 있다.
  - C1 호출 쪽·C2 `nonzero_sum/run_loc_tkp.jl`: 인스턴스마다 마감 = 시작 + TL 을 프리솔브에 넘기고 (남은 시간이 없으면 건너뜀), `max_iter = 10^7`. **서버 bd 큐의 sed (`time_limit=TL,` 뒤에 max_iter 를 넣음) 는 고정 worktree `wt_s20` 에 쓰므로 영향 없음. 저장소 판에 같은 sed 를 쓰면 max_iter 가 두 번 들어가니 쓰지 말 것.**
  - C3 `docs/nz_ccg_bnp_scripts/grb_oracle_cfg.jl`: Gurobi 가 Ω 를 연속 모형으로 풀어 ObjBound 가 없을 때 (`MOI.GetAttributeNotAllowed`), OPTIMAL 이면 값을 상한으로, 아니면 +Inf. 다른 오류는 그대로 던진다. PC 의 zero-sum grb 줄 (아직 시작 전) 부터 이 판을 쓴다. 서버 `wt_orc` 사본은 그대로.
  - 무작위 L 인스턴스 실행 사본 (`small_ladder/run_loc_tkp_L.jl`) 은 스크래치 경로가 박힌 기록본이라, 돌릴 때 저장소 `run_loc_tkp.jl` 에서 다시 만든다 (계획 C4).

## 7. 12-04 밤: zero-sum 을 서버로 옮김

- **사용자 지적 (22:00).** "애초에 이 PC 로 돌리면 안 되지, 너가 직접 엠디에도 썼잖아. 실험은 같은 머신에서 돌려야 되는데." 규칙 문서 A4 (같은 기계) 와 C17 (정한 기계에서만), 계획 v2 의 "서버 시간" 추정, zs 문서 1~8 절 (zero-sum 계산 판은 모두 서버) 과 어긋나게 9 절 큐를 PC 에 걸었다. 그때 적은 이유 "가치 실험과 같은 PC Julia" 는 인스턴스 지문이 같으면 이유가 안 된다.
- **한 일.**
  1. PC 의 zero-sum 줄 (abb bash 6316, julia 15100) 과 grb·bd 대기 실행을 멈췄다. 멈춘 판은 grid5x5 시드 3 r = 0.2 (RESULT 없음). PC 에 남은 판 = Ours r = 0.1 50 판 (모두 Optimal) + r = 0.2 grid5x5 시드 42·1·2. **표에는 쓰지 않고 서버 판과 값 대조 (A8) 에만 쓴다.**
  2. 인스턴스 지문 대조 (C7). PC (Julia 1.11.2) 로그의 w 와 서버 (Julia 1.13.1) 의 예전 zero-sum 판 (`zs_bp`, `zs_bp_g3s`) 의 w 를 겹치는 25 개 (γ = 2, 시드 42·1~4, 다섯 망) 에서 비교해 모두 같다. 시드 5~9 는 서버 첫 판의 w 를 PC 로그와 비교한다.
  3. 서버에 worktree `~/rbng_runs/wt_zs` (b35f87c, C1~C3 포함) 를 만들고 `docs/nz_ccg_bnp_scripts/srv_zs_rad_queue.sh` (= `zs_rad_queue.sh` 의 서버판) 를 `~/rbng_runs/` 에 올렸다. B&P 사본은 `gen_zs.py` 로 만들고 root 한 줄만, Benders 는 `run_zs_bd.jl` 의 root 한 줄만 바꾼다 (바뀐 줄 수를 검사). 스레드는 서버 입지 판과 같게 abb 12, grb 16, bd 12 + 일꾼 11. 판마다 1 분 부하를 `.load` 에 남긴다. 5 분 안에 RESULT 없이 끝난 판이 잇달아 셋이면 그 줄을 멈춘다 (Julia 1.13 에서 처음 도는 코드라서).
  4. 대기 실행 3556301 을 걸었다. 입지 마지막 대기 (3253756) 가 끝나고 내 Julia 가 없으면 시작한다.
- **시간 (추정).** 입지 큐가 12-07 밤에 끝나면 zero-sum 이 이어진다. Ours 175 판은 PC 에서 r = 0.1 50 판이 약 2.5 시간이었고 크기 2 (γ = 3, S = 20) 는 예전 서버 20 판에 8.6 시간이었으므로 약 20 시간. Ours+G·Benders 각 175 판은 처음 돌리는 조합이라 TL 1 시간을 다 쓰는 판의 비율에 따라 각 1~3 일. **모두 끝나는 때는 12-10~12-13 사이로 본다.**
- **남은 질문.** 무작위 입지 행 (L4·L3) 의 Ours·Ours+G·Benders 판 (md 11.42) 은 PC 12 스레드 판이다 (규칙 문서 B3). 같은 기계 원칙이면 이 행도 서버에서 다시 돌려야 하고, 계획한 Benders + Gurobi oracle (작은 인스턴스) 도 서버에서 돌린다. 사용자 결정 대기.

## 8. 12-05 TODO (사용자 결정, 나중에 할 일)

| # | 할 일 | 사용자 말 | 범위·비용 (추정) | 메모 |
|---|---|---|---|---|
| T1 | 가치 절 결정을 정확 해법으로 다시 풀기 | "가치결정은 나중에 이그잭틀리 다시 풀어서 정확히 본다 가정하고 그건 엠디에 todo로" | 입지: 150 인스턴스 × r 세 값 × Belief·Coupled·Product (Nominal·Data-DR 은 x 마다 LP 라 이미 정확). zero-sum: 50 × r 세 값 × Belief·Coupled | zero-sum Coupled-DR 은 서버 큐 주 표 (가치 실험 50 개, 같은 집합 main3) 의 Ours 결정을 그대로 쓸 수 있다. 입지 계산 표 지리는 시나리오 추출이 달라 따로 돌린다. 입지 Coupled 450 판만 Ours SGM 319~860 s 로 약 80~110 시간, 세 모형이면 그 세 배 안팎 (서버 한 대, 한 번에 한 판). 끝나면 OOS 를 다시 평가하고 국소 탐색 결정과 몇 개가 바뀌는지 보고한다. 원고의 "in-sample values are lower bounds" 문장들과 빨간 메모 "Certify a sample" 을 지운다 |
| T2 | belief 컷 효용을 따로 검증한 뒤 넣을지 결정 | "빌리프컷 효용성을 다시한번 따로 검증하고 넣지말지 고민하기로" | 미정 | 지금 서버 Benders 판은 모두 belief 컷을 켰다 (입지 `run_loc_tkp.jl` 의 LT_BELIEF 기본 1, zero-sum `run_zs_bd.jl` 의 belief_cuts=true). 끄는 스위치 `belief_cuts=false` 가 이미 있다 (2026-11-01 2×2 ablation 의 네 번째 칸). B&P (Ours) 는 belief 를 블록 (열) 로 쓰는 방법이라 belief 컷을 끄는 대상이 아니다. 후보: 빼기, 비중 낮추기. 결정 전까지 원고 기여 3 의 belief 컷 문장과 zero-sum 표의 Ours−B·Belief 열은 보류 |

- 6 절의 "단일 수준 모형을 만들 수 없다" 는 부정확하다. 다항 크기 MILP 는 문제가 Σ₂ᵖ-완전이라 Σ₂ᵖ = NP 가 아니면 없지만, 지수 크기 확장형 (모든 follower 형의 블록, 또는 모든 x 의 affine cut) 은 있다. 12-05 분석을 원고에 옮길지는 사용자 확인 뒤.
- **12-05 낮 갱신.**
  - T2 결정: "이미 빌리프컷이 켜져 있다면 그냥 본문에는 아주 짧게 언급". ablation 열 없이 Benders 방법 문단에 한 줄 (paper 66abc90, push 전).
  - E-G (모든 x 열거 + Gurobi) 는 뺀다 (사용자: "제대로 된 벤치마크 모델이 아니야, x 공간이 작다는 부정적 뉘앙스만").
  - 모든 follower 형을 미리 열거한 확장형도 뺀다. x 와 무관하게 만들 수는 있지만 recourse 쌍대 꼭짓점·활성 집합·꼭짓점 열거가 모두 지수다.
  - 반지름: ε̂ 는 보정하지 않는다. 표본 수로 해석해 원고에 적었다 (균등 참분포 S = 10 에서 95% TV 덮음 반지름 0.1·0.2·0.3 ↔ 표본 약 300·75·30 개, 모의 실험). ε̃·δ 는 모형 매개변수로 두고 coupling 표로 보인다.
  - 범용 bilevel 솔버 비교 후보: ε̂ = 0 (Belief-DR) 은 KKT 상보성 이진과 CVaR 최악 (1−β)S 개 선택으로 min–max MIBLP 가 되어 MibS 에 넣을 수 있다. ε̂ > 0 은 ν·φ 곱이 남아 안 된다. 진행은 사용자 결정 대기.
- **12-05 12:20 서버 큐.**
  - 입지 grb 시드 1 r = 0.1·0.3 chain (163458) 이 12:05 에 끝났고, 이어서 Ours r = 0.2 재실행 (2310084) 이 시작됐다.
  - grb 지리 9 r = 0.1 은 6 분 만에 signal 11 (segfault, EXIT 139) 로 RESULT 없이 죽었고, 재실행 목록에도 없었다.
  - 그래서 zero-sum 대기 실행 3556301 을 멈추고 새 대기 실행 1307204 로 바꿨다. 순서: g8 재실행 대기 (3253756) 가 끝나면 → 죽은 로그를 `_segv` 로 옮기고 grb g9 r = 0.1 재실행 → 내 Julia 가 없으면 zero-sum all.
  - 다시 죽으면 표에서는 못 푼 판으로 세고 각주를 단다.
- **Ours+G 시드 1 결과 (TL 3,600 s, 서버 16 스레드).** r = 0.1 은 3/14 Optimal (지리 4·10·15). 지리 1~8 은 bd 와 겹쳐 돌아 재실행 대기 중이고, 지리 9 는 segfault 로 재실행 대기 중이다. r = 0.3 은 0/15 이고, 간격 0.8%~215% (지리 13 만 1% 아래). 같은 칸의 Ours 는 r = 0.1 이 15/15, r = 0.3 이 14/15.

## 9. 12-05 밤: 범용 bilevel 풀이기 (MibS) 비교 준비 (사용자 "둘 다 진행")

- **설치.** COIN-OR 공식 MibS 1.2.2 빌드를 GitHub 릴리스 (coin-or/MibS, releases/1.2.2) 에서 받았다.
  - PC: Windows msvc17 zip (25 MB), `C:/Users/user/mibs_1.2.2`.
  - 서버: Ubuntu22 static tar (24 MB), `~/opt/mibs-1.2.2`. 서버에는 g++ 가 없어 미리 빌드된 판을 썼다.
  - 이 빌드의 하위 MILP 풀이기는 SYMPHONY (기본) 와 Cbc 이고, LP 는 Clp 다. 소스상 하위 풀이기 선택지는 Cbc·SYMPHONY·CPLEX 이며, CPLEX 는 이 빌드에 없다. **Gurobi 는 지원하지 않는다.**
  - 문서 예제와, 하위 연속 변수가 있는 변형 예제 모두 바르게 푼다.
- **작성기** `nonzero_sum/nz_mibs.jl`. zero-sum Belief-DR (ε̂ = 0) 을 min–max MIBLP 로 쓴다.
  - follower 2 단계 LP 의 KKT 를 이진 + big-M 으로 쓴다. big-M 은 max-flow 절단형 쌍대에서 증명한 값이다 (π ≤ d_s, κ ≤ 1, 여유는 용량 상한).
  - CVaR 는 (1−β)S 개 최악 선택 이진으로 쓴다 (q̂ 균등, (1−β)S 정수일 때).
  - 출력은 MPS + 이름 기반 aux. ε̂ > 0 은 ν·φ 곱이 남아 MIBLP 가 아니므로 오류를 낸다.
- **검증** `docs/nz_ccg_bnp_scripts/mibs/mibs_val.jl`. 고정 x̄ 에서 big-M MILP 와 indicator KKT (`nz_kkt_value`, big-M 없음) 를 비교했다.

| 인스턴스 (Abilene 시드 42, γ 1, ε̃ 0.2) | x̄ | indicator | big-M MILP | Ours |
|---|---|---|---|---|
| S 2, β 0 | {5} | 10.366333 | 10.366332 (0.0 s) | x\* = {5}, [10.315, 10.366] |
| S 2, β 0 | {4} 외 6 점 | 21.514040 | 21.514040 | — |
| S 5, β 0.4 | {5} | 11.813691 | 11.813691 (0.2 s) | x\* = {5}, [11.755, 11.814] |
| S 5, β 0.4 | {4}, {12} | 21.170829 (TL, 상한 21.91) | 21.170829 (0.4 s) | — |

- **MibS 결과 (PC, 한 번씩).**
  - S 5, β 0.4, 기본 설정: 600 s 에 62,029 노드, 해 없음 (하한 0).
  - S 2, β 0, 기본 설정 (분수 변수 분기): 900 s 에 647,599 노드, 해 없음.
  - 같은 판에 `-MibS_branchStrategy 1` (x 먼저 분기): 144 노드, incumbent x = {4} 값 21.514 (위 표의 참값과 같음), 간격 2,151%. x 를 고정한 하위 MILP 두 번에 735 s 가 들었다 (SYMPHONY, 같은 MILP 를 Gurobi 는 0.1 s).
  - `-MibS_feasCheckSolver Cbc`: 하위 MILP 하나를 푸는 중에 600 s 제한을 넘겨 바깥 700 s 시간 제한으로 끊김, 해 없음.
- **판단.** 정식화는 맞다. 다만 MibS 의 실패는 대부분 하위 MILP 풀이기 (SYMPHONY·Cbc) 속도에서 온다. 그래서 그대로 내면 풀이기 비교가 된다. 범용 기준 조합 (MibS + BD-KKT (Gurobi) / CPLEX 판 MibS) 은 사용자 결정 대기.
- **덧붙임.** zero-sum Ours 의 RESULT 줄은 belief 모드에서도 delta 에 ZDELTA 환경 변수 값 (기본 0.1) 을 찍는다. 머리 줄의 δ Inf 가 실제 값이다.
- **12-05 밤 결정과 큐.**
  - MIX++ 는 쓰지 않는다. 실행 파일 + 저자 라이선스 요청 + CPLEX 12.7 이 필요하고, 받는 문제는 MibS 와 같이 Belief-DR 뿐이다.
  - MibS 는 가볍게 남긴다 (사용자 "남기고 가볍게"). Silva 처럼 본문 한 문단 + 부록 표.
  - P2 는 세 방법으로 바꿨다 (사용자 "(나) 로 해봐"). Ours (Ω + α-B&B), Ours+G (Ω + Gurobi), Ours+K (KKT 비볼록 MIQP + Gurobi, S = 10 만, `ORACLE=kkt`).
    - PC 시험 L4 시드 1 S 10: Ours+K 의 KKT oracle 이 같은 x̄ 를 300 s 씩 두 번 풀고도 incumbent 가 없음 → TL 간격 200% (Ours 47 s Optimal).
  - 원고 논리 (사용자): oracle 절에서 KKT MIQP 대신 쌍선형 Ω 를 쓰는 이유를 주장하고, P2 가 두 가지를 보인다.
    - Ours+G 대 Ours+K: 정식화의 가치.
    - Ours 대 Ours+G: spatial B&B 의 가치.
    - 한계: ε̂ = 0 이면 KKT 가 MILP 가 되어 빠르다. 그래서 주장 범위는 ε̂ > 0.
  - 서버.
    - wt_p2 를 a41ca25 로 옮기고 `srv_p2_queue.sh`·`srv_mibs_queue.sh` 를 `~/rbng_runs` 에 올렸다.
    - MibS 대기 실행 2677090 은 P2 대기 실행 (2366739) 뒤에 돈다.
    - MibS 판 구성: zero-sum 다섯 망 시드 42, γ 2, S 10, Belief-DR, MibS 기본 설정·Ours, 모두 단일 스레드, TL 3,600 s.

## 10. 12-05 정리 (사용자 "지금까지 논의한 거 정리해서 필요한 것만 md 에")

### 10.1 결정

| 주제 | 결정 |
|---|---|
| 실험 불안의 원인 | 양이 아니라 질. 기여 3 의 두 효과를 받칠 표, 가치 절의 국소 탐색, 외부 비교 상대 |
| 단일 수준 재정식 | 다항 크기 MILP 는 Σ₂ᵖ = NP 가 아니면 없음. 지수 크기 확장형은 둘 (모든 follower 형의 블록 = B&P 의 바탕, 모든 x 의 affine cut = Benders 의 바탕). 형을 미리 열거하는 것은 x 와 무관하게 가능하지만 지수라 벤치마크에서 제외 |
| 범용 비교 | MibS 를 가볍게 (zero-sum 다섯 망 Belief-DR, 단일 스레드, 본문 한 문단 + 부록 표, 풀이기 차이 명시 = Silva 의 MIX++ 틀). MIX++ 제외. E-G (모든 x 열거 + Gurobi) 제외 ("X 가 작다는 부정적 뉘앙스") |
| P2 | 바깥은 B&P 고정, oracle 만 셋: Ours (Ω + α-B&B), Ours+G (Ω + Gurobi), Ours+K (KKT 비볼록 MIQP + Gurobi, S = 10 만). Coupled-DR r 0.2, L4 시드 1~10, S 10·20·50, TL 3,600 s. Belief-DR 은 P2 에서 다루지 않음 |
| P2 의 원고 역할 | oracle 절에서 "KKT MIQP 대신 쌍선형 Ω" 를 주장 (근거: ① Ω 는 x 와 무관해 해 하나가 모든 x 에서 유효한 cut, KKT 는 x̄ 의 값만 주고 cut 은 α\* 고정 LP 로 돌아가야 함 (`nz_bd_kkt.jl`, B&P 는 원래 그렇게 돎), ② 비볼록이 h × belief 에만 있어 분기 차원이 S 로 안 늚 vs KKT 는 상보성 이진이 S 에 비례 + CVaR × φ 쌍선형, ③ 벌점 상수가 모자라도 상한 유효 vs big-M). Ours+G 대 Ours+K = 정식화의 가치, Ours 대 Ours+G = spatial B&B 의 가치. **범위는 ε̂ > 0** (ε̂ = 0 이면 KKT 가 MILP 라 빠름, 0.1~0.4 s 실측) |
| 반지름 | ε̂ 는 보정하지 않고 표본 수로 해석 (균등 참분포 S = 10, 95% 덮음 반지름 0.1·0.2·0.3 ↔ 표본 약 300·75·30). ε̃·δ 는 모형 매개변수, coupling 표로 보임 |
| belief 컷 | 켠 채로, 본문에 한 줄. ablation 없음 |
| T1 (8 절) | 가치 절 결정을 정확 해법으로 다시 풀기는 나중 |

### 10.2 원고에 쓸 것 (대기)

1. oracle 절: 위 ①~③ (범위 ε̂ > 0). 지금 쓸지 P2 뒤에 쓸지 사용자 결정 대기.
2. 실험 절: MibS 한 문단 + 부록 표 (단일 스레드, SYMPHONY 대 Gurobi, Belief-DR 부분집합인 이유).
3. 단일 수준 재정식 서술 (다항 크기 MILP 없음 + 지수 크기 확장형).
4. 그림 문단의 "r = 0.2 는 r 중 최댓값의 0.7% 안" (OOS 로 고른 것처럼 읽힘): 대표 r 을 고르는 기준은 미정.
5. 서론 기여 3 의 belief 컷 문장 수위, zero-sum 표 머리 (Ours−B·BD-G·BD-KKT 옛 이름 → Ours·Ours+G·Benders).
6. paper 66abc90 (반지름 서술 + belief 컷 한 줄) push 대기 ("푸시해").

### 10.3 서버 큐 (12-05 23:40 점검, 한 번에 한 판, 대기 실행 체인 모두 살아 있음)

| 순서 | 내용 | 대기 실행 PID |
|---|---|---|
| 1 | Ours 시드 2 (r 0.1·0.2·0.3), 지금 지리 15 r 0.3 | 3042530 |
| 2 | Benders r 0.1·0.3 → Ours+G 재실행 지리 1~7 (r 0.1, bd 와 겹쳤던 판) | 3247460 |
| 3 | Ours+G 지리 8 재실행 | 3253756 |
| 4 | Ours+G 지리 9 재실행 (segfault) → zero-sum 전체 (abb → grb → bd) | 1307204 |
| 5 | P2 (wt_p2 = a41ca25) | 2366739 |
| 6 | MibS 가벼운 판 | 2677090 |

- 부하 12 (한 판). 메모리 18/121 GB, 디스크 47%.
- 오늘 끝난 판:
  - Ours r 0.2 시드 1 재실행: 15/15, SGM 427 s (옛 판 860 s 는 두 판 동시 실행).
  - 시드 2: r 0.1 15/15 SGM 306 s, r 0.2 14/15 596 s, r 0.3 14/14 765 s (지리 15 도는 중).
- 예상: 입지는 12-07 밤까지, zero-sum 은 12-10~13, 이어서 P2 (40~60 시간), MibS (약 10 시간).

**12-07 07:50 점검 (사용자 "잘 돌아가는지 주기적으로 모니터링").**

- 대기 실행: 3042530 (Ours 시드 2) 끝, 나머지 다섯 개 살아 있음. 지금 grb 재실행 r 0.1 (지리 1·2·3 끝, 지리 4 도는 중). 부하 14, 메모리 23/121 GB.
- Benders r 0.1·0.3 은 12-07 04:50 에 끝남 (예상보다 반나절 빠름). 그래서 grb 재실행 → g8 → g9 → zero-sum 이 모두 앞당겨짐 (zero-sum 시작은 12-07 오후 예상).
- 시드 2 마지막 판 지리 15 r 0.3: TimeLimit 간격 1.41%. 그래서 시드 2 r 0.3 은 14/15.
- **Benders (입지, r 0.1·0.2·0.3) 결과와 이상 두 가지.**
  - 거의 모든 판이 TimeLimit, UB = Inf, LB = −9,997,550 (= t₀ 하한 −10⁷ + 출점비), 반복 약 5,900 번, 전역 oracle 0 번. 이는 r 0.2 판 (bdq, 12-01) 과 같은 양상이다.
  - **지리 9 r 0.3 은 틀린 Optimal 이다.** 465 s, x = {}, LB = 0 으로 끝났다. 반복 1,790 에서 마스터 LB 가 −9,998,100 에서 0 으로 뛰었다. 그러나 Ours 의 UB 는 −987.02 (x = {3:300;12:200}) 이므로 LB 0 은 무효다. **표에서는 미해결로 세고 각주를 단다.**
    - PC 에서 같은 설정으로 다시 돌렸지만 (1,500 s, 2,799 반복) LB 가 뛰지 않았다. 마스터 MIP 의 스레드 비결정성으로 보인다.
    - 쌓인 cut 2,798 개를 X 전체 (8,464 개) 에서 재어 보니, 함의하는 마스터 최적은 −9,997,950 이고 x\* 에서 −10,486 ≤ −987 이다. 즉 cut 자체는 유효하다.
    - 반면 cut 계수가 |기울기| ~10¹⁰, 절편 ~−2·10¹⁰ 이다. 자기 x̄ 에서의 값 (~−5·10⁴) 은 10¹⁰ 크기 수의 차로 나온다 (λᵁ = 10⁴ 탓으로 보임).
    - 그래서 원인은 **마스터의 수치 오류로 추정한다 (재현은 못 함).** 저장소의 Benders 는 마스터 `optimize!` 뒤에 termination status 를 확인하지 않는다 (`nz_benders.jl` 417 행).
  - **죽은 판 둘.** 지리 5 r 0.3 이 15 분 만에 죽었다 (`nz Ω: DUAL_INFEASIBLE`, menu 단계 belief LP, `nz_benders.jl:428`). r 0.2 지리 1 도 같은 오류로 죽었다 (11 월 말, 원인 미조사). 이 두 판도 미해결로 센다.
- 진단 스크립트: scratchpad `diag_bd_g9.jl` (저장소 코드는 고치지 않음).

**12-07 13:30: 입지 큐가 모두 끝나고 zero-sum 이 시작됐다.**
- 입지 세 방법 × 반지름 세 값의 최종 표는 md 11.44 끝에 있다. Ours 는 30/30·29/30·28/30, Ours+G 는 3·1·0/15, Benders 는 0/15 셋.
- zero-sum 첫 판 (grid5x5 시드 42 r 0.1) 은 Optimal 31.8486 로 PC 판과 같고, w 지문도 같다.
- 시드 5~9 의 지문은 서버 첫 판이 나오면 PC 로그와 비교한다 (scratchpad `zs_fp.sh`).

### 10.4 남은 사용자 결정

- Benders 칸: 지리 9 r 0.3 의 틀린 Optimal 과 죽은 두 판은 미해결 + 각주로 처리 (제안). cut 계수 10¹⁰ 은 원고에서 "Benders cut 계수가 λᵁ 에 비례해 커진다" 로 쓸 수 있다. 계수 조임 (이진 x 에서 유효) 이나 마스터 상태 확인을 넣고 Benders 를 다시 돌리는 방법도 있다 (서버 45 시간, 코드 수정이라 허락 필요).

- B3: 무작위 L4·L3 행을 서버에서 다시 돌릴지. P2 의 S = 10 Ours·Ours+G 가 L4 를 서버 TL 3,600 s 로 돌리지만, L3 와 Benders 칸은 남는다.
- oracle 절 문단을 쓸 시점, 원고 push.

### 10.5 12-08 Benders 수치 수정 (사용자 "수치문제면 튜닝해바")

- **실패 자리 바로잡음.** 10.3 의 "죽은 판 둘" (지리 5 r 0.3, 지리 1 r 0.2) 은 마스터가 아니라 menu 단계 belief LP (`nz_omega.jl:447`) 다. 마스터 수치 문제는 지리 9 r 0.3 의 틀린 Optimal 하나다. 두 판 모두 menu 원소는 it 1 의 local 해 (x = {}) 하나뿐이었다.
- **마스터 (커밋 1f04598).** `_add_cut!` 이 cut 계수를 조인다 (coefficient strengthening. x 0/1, 1ᵀx ≤ γ, t₀ ≥ L = −10⁷ 위에서 같은 제약). 마스터 상태가 OPTIMAL 이 아니면 오류. 하한 = `objective_bound` (목적 −10⁷ 근처에서 기본 MIPGap 10⁻⁴ 는 절대 ~10³ 허용). `cut_tighten = false` 로 예전 판.
  - 지리 9 cut 2,798 개: 계수 최댓값 2.9·10¹⁰ → 3·10⁷, X 8,464 점에서 max(L, cut) 상대 차 6·10⁻¹⁰.
  - cut 을 원래 순서로 하나씩 넣으며 마스터 2,798 번 재생 (MIPGap 0): 원래·조임 모두 열거값과 같음, 마스터 시간 1,366 s → 868 s. 기본 MIPGap 에서는 둘 다 열거값보다 최대 상대 7.5·10⁻⁵ 높음 (위의 MIPGap 몫).
  - 한계: 지리 9 의 x = {} Optimal 은 PC 에서 재현되지 않았다. 수정의 근거는 계수 범위를 10¹⁰ → 3·10⁷ 로 줄인 것과 상태 검사다.
- **belief LP (커밋 1236de0).** `nz_solve!` 에서 belief LP 가 DUAL_INFEASIBLE·INFEASIBLE_OR_UNBOUNDED 이면 dual simplex 로 한 번 다시 풀고, 그래도 OPTIMAL 이 아니면 예전처럼 오류.
  - PC 재현: 지리 5 r 0.3 의 menu belief LP 를 X 8,464 점에서 사전식 warm start 로 풀면 2 점 ({3:400;11:200;13:300}, {6:300;13:300;14:300}) 이 DUAL_INFEASIBLE. 같은 점을 dual simplex·barrier 로 풀면 같은 값으로 OPTIMAL (NumericFocus 3 은 한 점만 고침). 무작위 순서·지리 1 r 0.2 에서는 0 번. 같은 사전식 훑기를 다시 돌리면 재현 안 됨 (드물고 경로 의존).
- **수정판 PC 판 (지리 5 r 0.3, TL 3,600 s, PC 8 스레드, 처음 15 분은 다른 시험과 겹침):** 오류 없이 TimeLimit, 반복 4,990, UB 없음, LB −9,998,500. 서버 예전 판 (지리 5 r 0.1: 반복 5,795, UB 없음) 과 같은 양상이다. 고쳐도 Benders 는 X 를 하나씩 훑는 열거에서 벗어나지 못하므로, 입지 Benders 칸 (0/15 셋) 은 바뀌지 않을 것으로 본다.
- 스크립트: scratchpad `tune_cut_tighten.jl`, `tune_blp_sweep.jl`, `tune_blp_fixcheck.jl`, `tune_check_repo.jl`.

### 10.6 12-10 P2 S = 10 결과 (서버, 02:33~15:55)

L4 시드 1~10, Coupled-DR r 0.2, TL 3,600 s, 바깥 B&P 고정. 시간 단위 s, TL 칸은 끝난 간격.

| 시드 | Ours | Ours+G | Ours+K |
|---|---|---|---|
| 1 | 24 | 952 | TL 200% |
| 2 | 25 | 170 | TL 186% |
| 3 | 27 | 1,127 | TL 165% |
| 4 | 34 | 66 | TL 197% |
| 5 | 37 | 199 | TL 196% |
| 6 | 24 | TL 0.77% | TL 205% |
| 7 | 29 | 270 | TL 200% |
| 8 | 61 | 1,411 | TL 169% |
| 9 | 24 | 57 | TL 229% |
| 10 | 130 | TL 1.64% | TL 192% |
| 풀림 | 10/10 | 8/10 | 0/10 |
| SGM (shift 10, 미해결 3,600) | 36 | 495 | 3,600 |

- **Ours+K.** 열 판 모두 같은 양상이다. 1 단계가 911~914 s 이고 (KKT MIQP oracle 이 900 s 상한에 걸림), 노드 하나가 주차된 채 끝난다. UB 가 참값과 멀어 간격이 165~229% 다. 12-05 밤 PC 시험 (시드 1) 과 같다.
- **Ours+G.** 못 푼 두 판 (시드 6·10) 도 1 단계가 911 s 다 (Gurobi Ω oracle 이 900 s 상한에 걸림). 푼 판에서도 Ours 보다 2~42 배 느리다.
- **값 검산.** 열 판 모두 Ours 와 Ours+G 의 [LB, UB] 가 겹친다. Ours+K 의 구간은 모두 Ours 의 구간을 품는다.
- **원고 연결 (10.1 의 P2 역할).** Ours+G 대 Ours+K (8/10 대 0/10) 는 정식화의 가치를 보이고, Ours 대 Ours+G (SGM 36 대 495) 는 spatial B&B 의 가치를 보인다. 범위는 ε̂ > 0 이다.
- 이어서 S = 20 이 15:55 에 시작했다 (Ours·Ours+G 만, 남은 40 판).

### 10.7 12-10 zero-sum 에도 Ours+K (사용자 "P2 에서 제로섬도 해야 되는 거 아닐까", "PC 점검부터", "MibS 뒤에 넣기")

- **필요한 것.** zero-sum 의 Ours 대 Ours+G 는 주 표 (9 절, 세 반지름 150 판) 에 이미 있다. 빠진 것은 Ours+K 뿐이다.
- **주의 (spatial B&B 의 가치).** zero-sum 주 표에서는 Ours+G 가 더 빠르다 (SGM 29~30 대 Ours 49~68). 그래서 "Ours 대 Ours+G = spatial B&B 의 가치" 는 입지에 한정해 쓴다.
- **PC 점검 (grid5x5 시드 42, r 0.2, γ 2, S 10, 상자, TL 1,200 s, 16 스레드).** 오류 없이 Optimal 648 s, [33.1061, 33.2724].
  - 서버 Ours 30 s·Ours+G 20 s 의 [32.9515, 33.1171] 과 겹친다.
  - KKT oracle 은 두 번 모두 300 s 상한에 incumbent 없이 멈췄다. 그러나 상계 33.27 이 참값의 0.5% 안이라 B&P 가 있던 belief 블록으로 분기해 끝냈다.
  - 입지 (10.6) 에서는 이 상계가 참값과 165~229% 떨어져 한 판도 못 풀었다. 즉 zero-sum 에서 KKT 의 약점은 "못 푼다" 가 아니라 "20~30 배 느리고 incumbent 를 못 찾는다" 로 나타날 수 있다. 원고 서술은 서버 판을 보고 정한다.
  - 한계: 한 판, PC 시간. Ours+K 시간은 oracle 한 번의 상한 (300 s) 에 거의 묶인다.
- **서버 큐.** `srv_zs_kkt_queue.sh` (`~/rbng_runs/zs_kkt`). 다섯 망 × 시드 42·1, r 0.2, γ 2, S 10, TL 3,600 s, Ours+K 만 10 판, -t 16,1, 최대 10 시간.
  - 코드는 wt_p2 (a41ca25) 다. 주 표의 wt_zs (b35f87c) 와 풀이기 차이는 ccgbp.jl 의 ORACLE = kkt 와 기본값이 예전 그대로인 INST·MODEL 스위치, 그리고 gen_zs.py 치환 문자열뿐이다.
  - 대기 실행 334829: MibS 대기 실행 (2677090) 이 끝나고 julia·MibS 가 모두 멈추면 시작한다.
