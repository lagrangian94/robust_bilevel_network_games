# 지워진 입지 코드 복원 (2026-12-02)

Windows 저장 공간 센스가 %TEMP% 아래 scratchpad 의 1 주 지난 파일을 지워, 입지 가치 실험 (원고 6.1.4) 의 인스턴스 생성 코드와 원자료가 사라졌다. 원자료 (결정·평가 CSV) 는 복원할 수 없고, 코드는 Claude Code 대화 기록 (`~/.claude/projects/.../*.jsonl`) 에 남은 생성·수정 명령을 같은 순서로 다시 실행해 되살렸다.

## 복원한 파일

| 파일 | 원래 위치 (지워짐) | 만든 명령 (`calls/`) |
|---|---|---|
| `scratch_old/box/nz_exact_eval_box.jl`, `nz_omega_box.jl` | `<옛 scratchpad>/box/` | 000 (`mk_box_copies.py` 작성·실행), 001 (패턴 수정 후 재실행) |
| `scratch_old/geo/nz_data_geo2.jl`, `fac_builder_geo2.jl` | `<옛 scratchpad>/geo/` | 003 (`mk_geo2.py`), 009 (`GEO_REGION` 추가), 012 (`geo_theta` 덧붙임) |
| `scratch_old/geo/pick_cities.py` | 같음 | 005 (작성), 009 (`ne`·`west` 추가) |
| `scratch_old/geo/sgb128_weight.txt` | 같음 (`geo/dl/` 에서 복사) | 저장소 `nonzero_sum/data/sgb128/sgb128_weight.txt` (같은 Burkardt 파일, b468b11) |
| `../mechW.jl` | 세션 scratchpad | `head -99 dwLeanP.jl; head -80 zs_body.jl; cat mech_body.jl` (2026-11-17 명령 그대로). `mechWR.jl` 과 비교해 차이는 R 판의 부족분 열뿐 |
| `../coupY.jl` | 세션 scratchpad | `head -117 dwLeanB.jl; cat coupY_body.jl` |
| `../onWP_list.txt` | 세션 scratchpad | 045: `for s in 1..10; for g in 1..15; echo "$g $s"` (onW_list.txt 사본) |

- 원본 저장소 파일은 그때 상태로 읽어야 해서 `snap_0fa4808/` 에 커밋 0fa4808 (2026-11-07, 2026-11-21 의 a313847 전까지 바뀌지 않음) 판을 꺼내 두었다. 지금 HEAD 의 `nz_resp_heuristic.jl` 은 `nz_gx` 를 쓰므로 복원한 `nz_data_geo2.jl` 과 함께 쓰면 안 되고, 스냅숏 판을 써야 한다.
- 재현 스크립트: `mk_geo2_replay.py` (= `mk_geo2.py` 에서 읽는 경로만 스냅숏·새 위치로), `patch001.py`, `patch009.py`, `append012.jl`. 기록 추출은 `scan_transcripts.py`, `dump_calls.py`, `heredoc.py`.

## 검증

`chk_vq.jl` (= `zsW.jl` 앞 172 줄, SPD 와 반응 휴리스틱 경로만 바꿈) 로 지리 10, 시드 5, 설정 `dwps3` 의 다섯 결정에서 리더 값 Vq (q̂ 아래 follower 반응, CVaR) 를 계산해 2026-11-19 기록 (`geo/zss3g/dec_g10_s5.csv`) 과 비교했다. 다섯 개 모두 소수점 넷째 자리까지 같다.

| 결정 | 기록 | 복원 |
|---|---|---|
| N (표 1) {2:200;5:300;12:200} | −3055.6933 | −3055.6933 |
| N (표 2) {9:300;11:300;12:200} | −3276.7106 | −3276.7106 |
| B0.1e {2:200;5:400} | −2698.9816 | −2698.9816 |
| B0.3e {2:200;5:300} | −2499.9815 | −2499.9815 |
| Cd0.0e {5:300;9:200;12:200} | −3036.7140 | −3036.7140 |

## 다시 돌릴 때

`docs/nz_location_takeorpay_scripts/` 의 실행 스크립트는 `const SPD` 가 지워진 %TEMP% 경로를 가리키고, 반응 휴리스틱을 저장소 HEAD 에서 읽는다. 다시 돌리려면 두 줄을 `chk_vq.jl` 처럼 바꾸고 (SPD → `recover/scratch_old/`, 반응 휴리스틱 → `snap_0fa4808/`), 출력도 저장소 쪽 폴더에 쓴다.
