# 제로섬 차단 게임 가치 분석: 인계 메모 (2026-11-19 낮)

사용자 결정 (2026-11-19): 제로섬 분석은 포크한 세션에서 따로 진행한다. 이 메모는 원래 세션이 멈춘 지점을 적은 것이다. 지시가 아니라 상태 기록이다.

## 하려던 것

입지 게임에서 쓴 틀을 제로섬 네트워크 차단 게임에 그대로 옮긴다.

- 네 모형: Nominal, Belief-only, Data-DR, Coupled. 집합은 TV 볼 ∩ 상자 (폭 r/√S), Coupled 의 δ = r/3, 반지름 0.1·0.2·0.3.
- 평가: 입지와 같은 γ × ζ 격자 (30 칸, 칸당 100 개), 수요 분포를 아는 조건 (진짜 = q̂, belief = p) 과 모르는 조건 (진짜 = p, belief = ρp + (1 − ρ)p₂, ρ = 1·0.75·0.5·0.25·0). 판정은 꼬리 (q95), 평균은 대가.
- 인스턴스: 네트워크 5 개 (grid5x5, polska, sioux_falls, abilene, nobel_us) × 시드. 생성은 `true_dro/factor_5/oos_coupled_eval.jl` 과 같다 (S = 10, 차단 2 개, β = 0.4).

## 만든 것

| 파일 | 내용 |
|---|---|
| `docs/zs_interdiction_scripts/zsi.jl` | 결정 단계 (`ZI_STAGE=dec`) 와 평가 단계 (`ZI_STAGE=eval`). 저장소 코드는 `network_generator.jl` 만 include |
| `docs/zs_interdiction_scripts/zsi_job.sh` | `bash zsi_job.sh <dec|eval> <net> <seed> [ZI_TAG=... ZI_BOX=...]`, 잠금 폴더로 중복 실행 방지 |

원본은 원래 세션 scratchpad 에 있다 (`C:/Users/user/AppData/Local/Temp/claude/a31bffbb1639accd/7fb80576-e557-4e86-9816-eed8962afe26/scratchpad/zsi.jl`, 출력은 같은 곳의 `zsi/<태그>/`). 스크립트 안의 출력 경로 `SPO` 가 그 scratchpad 를 가리키므로, 다른 곳에 쓰려면 그 한 줄을 바꾼다. 파일 끝의 `diag`·`diag2` 단계는 진단용 임시 코드다.

## 풀이 방식

- 결정 공간은 차단할 호 두 개의 쌍 전부 (300 ~ 2,850 개) 라 전체 열거한다.
- Nominal 과 Data-DR 은 열거 + LP 로 정확하다.
- Belief-only 와 Coupled 는 belief 쪽을 점 탐색한다 (하한). 모든 결정을 유효한 하한 (belief = q̂ 에서의 값) 으로 거르고, 탐색값이 현재 최적값에 닿으면 멈춘다. 최종 결정은 새 belief 점 약 600 개로 다시 확인한다.
- follower 는 belief 아래 기대 최대 흐름을 최대화하고, 최적 복구가 여러 개면 리더에게 가장 불리한 것을 고른다.
- 솔버는 기본 HiGHS (`ZI_SOLVER=gurobi` 로 바꿀 수 있음). Gurobi 라이선스가 2026-11-20 에 끝나서 HiGHS 를 기본으로 했다.

## 기존 정확 풀이와의 대조 (Polska, 시드 42, 상자 없음, ε = 0.3, δ = 0.1)

실행: `bash zsi_job.sh dec polska 42 ZI_TAG=valid ZI_BOX=0 ZI_RADII=0.3 ZI_DELTA=0.1 ZI_EXTRA=P0.3:0.3:0.6`, 109 초 (다른 작업 11 개와 함께).

| 모형 | 정확 풀이 (`value_eps0p3/S_10/polska_menu*.log`) | 이 스크립트 |
|---|---|---|
| Nominal | {3,33}, 15.15498764 (Optimal) | {3,33}, 15.154988 |
| Data-DR | {13,34}, 16.90862741 (Optimal) | {13,34}, 16.908627 |
| Product | {6,33}, 하한 17.9315 ~ 상한 18.0211 (Stalled) | {6,33}, 17.931542 |
| Coupled (δ 0.1) | {6,33}, 하한 17.9315 ~ 상한 18.0211 (Stalled) | {6,33}, 17.931542 |

한 건뿐이다. 다른 네트워크·시드에서는 대조하지 않았다.

## 이 대조에서 고친 것 세 가지 (다시 겪지 않도록)

1. **동률 처리는 시작점 여러 개가 필요하다.** "리더에게 가장 불리한 최적 복구" 는 볼록 함수의 최대화라 번갈아 풀기가 시작점에 따라 다른 곳에 멈춘다. 시작점 하나면 Polska 630 개 결정 중 12 개가 전수 계산 (꼬리 집합 210 개) 보다 낮았고 (최대 4.6%), Nominal 의 결정이 틀리게 나왔다. 시작점 11 개 (균등 + 시나리오 하나씩) 로는 630 개 모두 전수와 같았다. belief 가 균등 q̂ 일 때 최적 복구가 특히 많이 겹친다.
2. **LP 해를 집합 안으로 정리해야 한다.** 최악 분포 LP 의 해가 허용오차만큼 집합 밖에 있어 belief 후보에서 탈락하고 있었다 (`clean`).
3. **belief 가 진짜 분포를 조금씩 따라가는 경로를 후보에 넣어야 한다.** 제로섬의 최악은 "진짜 분포가 움직이고 follower 가 그것을 아는" 경우다. 이 경로 없이는 Product 가 belief = q̂ 값에서 멈춰 Data-DR 과 같은 결정을 냈다.

## 아직 안 한 것

- 평가 단계 (`ZI_STAGE=eval`) 는 한 번도 돌리지 않았다.
- 상자를 켠 본 설정 (`ZI_BOX=1`, 기본값) 도 돌리지 않았다.
- 설정 대장과 사전 예측을 적지 않았다. 본 실행도 시작하지 않았다.
- 입지에서 한 피해 분해 (수요만 / belief 만 / 함께) 에 해당하는 스크립트는 없다.

## 모형 이름 (2026-11-19 낮, 사용자 결정)

두 게임 공통으로 Nominal, Data-DR, Belief-DR (옛 Belief-only), Coupled-DR, Product-DR 을 쓴다. 본문 용어는 truth 대신 true distribution 을 쓰는 방향이다. `zsi.jl` 의 출력 식별자 (`D0.3`, `B0.3`, `C0.3`) 는 그대로다.

## 참고

- 기존 제로섬 가치 결과: `docs/robustness_value_todo.md` 5.1·5.3·5.4·6.1 ~ 6.3 절. 요지: Coupled = Product (50/50), 꼬리 이득은 follower 가 진짜 분포를 아는 경우의 헤징에서 나온다, β = 0 이면 결합 효과 없음이 증명된다. Belief-only 모형은 기존 결과에 없다.
- 자원 (2026-11-19 낮): 코어 12 개 중 11 개를 입지 실행이 18 시쯤까지 쓴다. 메모리 여유는 약 15 GB.
