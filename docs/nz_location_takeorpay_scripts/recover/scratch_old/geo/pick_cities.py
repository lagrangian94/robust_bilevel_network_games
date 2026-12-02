# 도시 조합 뽑기 (2026-11-08): SGB128 에서 15 도시를 무작위로 (시드 g), 그중 A 2 곳도 무작위. 환경변수 줄을 출력.
#   kuhn 이면 Yanıkoğlu–Kuhn 15 도시 + A = Saint Louis·San Jose (재현 확인용).
import random, sys
R = "C:/Users/user/robust_bilevel_network_games/nonzero_sum/data/sgb128/sgb128_name.txt"
names = [l.strip() for l in open(R, encoding="utf-8") if l.strip() and not l.startswith("#")]
g = sys.argv[1]
if g == "kuhn":
    K = ["Toronto, ON", "San Antonio, TX", "San Diego, CA", "San Jose, CA", "San Francisco, CA", "Winnipeg, MB", "Washington, DC", "Vancouver, BC",
         "Seattle, WA", "Tucson, AZ", "Sacramento, CA", "Tulsa, OK", "Wichita, KS", "Saint Louis, MO", "Toledo, OH"]
    assert all(k in names for k in K); C, A = K, ["Saint Louis, MO", "San Jose, CA"]
elif g == "ne":    # 설계 (2026-11-08): 동북부 인구 상위 15, A = 가장 큰 두 도시 (조밀한 시장, 기존 사업자 할당 < 자기 쪽 수요)
    C = ["Washington, DC", "Toronto, ON", "Rochester, NY", "Syracuse, NY", "Worcester, MA", "Springfield, MA", "Youngstown, OH", "Waterbury, CT",
         "Trenton, NJ", "Scranton, PA", "Reading, PA", "Utica, NY", "Wilmington, DE", "Schenectady, NY", "Wheeling, WV"]; A = ["Washington, DC", "Toronto, ON"]
elif g == "west":  # 설계: 서부 인구 상위 15, A = 남북 끝의 큰 도시 (San Diego·Seattle)
    C = ["San Diego, CA", "San Francisco, CA", "San Jose, CA", "Seattle, WA", "Vancouver, BC", "Sacramento, CA", "Santa Ana, CA", "Spokane, WA",
         "Tacoma, WA", "Stockton, CA", "San Bernardino, CA", "Reno, NV", "Salem, OR", "Santa Rosa, CA", "Salinas, CA"]; A = ["San Diego, CA", "Seattle, WA"]
else:
    rng = random.Random(int(g)); C = rng.sample(names, 15); A = rng.sample(C, 2)
print(f'GEO_CITIES="{";".join(C)}" GEO_A="{";".join(A)}"')
