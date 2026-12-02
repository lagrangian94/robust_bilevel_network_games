fn = "geo/fac_builder_geo2.jl"
t = open(fn, encoding="utf-8").read()
a = "const REGION = Dict(c => (lon = _geo_lon(c); lon >= 105 ? 1 : lon >= 89 ? 2 : 3) for c in GEO_CITIES)\n"
b = ('# GEO_REGION = lon (기본, 고정 경계) | tertile (고른 15 도시 안에서 경도 3 등분 5·5·5, 서→동. 한 권역에서 고른 조합용)\n'
     'const GEO_REGION = get(ENV, "GEO_REGION", "lon")\n'
     'const REGION = GEO_REGION == "tertile" ?\n'
     '    (o = sortperm([_geo_lon(c) for c in GEO_CITIES]; rev=true); Dict(GEO_CITIES[o[k]] => (k <= 5 ? 1 : k <= 10 ? 2 : 3) for k in 1:15)) :\n'
     '    Dict(c => (lon = _geo_lon(c); lon >= 105 ? 1 : lon >= 89 ? 2 : 3) for c in GEO_CITIES)\n')
assert t.count(a) == 1
open(fn, "w", encoding="utf-8", newline="\n").write(t.replace(a, b))
p = open("geo/pick_cities.py", encoding="utf-8").read()
a2 = 'else:\n    rng = random.Random(int(g)); C = rng.sample(names, 15); A = rng.sample(C, 2)\n'
b2 = ('elif g == "ne":    # 설계 (2026-11-08): 동북부 인구 상위 15, A = 가장 큰 두 도시 (조밀한 시장, 기존 사업자 할당 < 자기 쪽 수요)\n'
      '    C = ["Washington, DC", "Toronto, ON", "Rochester, NY", "Syracuse, NY", "Worcester, MA", "Springfield, MA", "Youngstown, OH", "Waterbury, CT",\n'
      '         "Trenton, NJ", "Scranton, PA", "Reading, PA", "Utica, NY", "Wilmington, DE", "Schenectady, NY", "Wheeling, WV"]; A = ["Washington, DC", "Toronto, ON"]\n'
      'elif g == "west":  # 설계: 서부 인구 상위 15, A = 남북 끝의 큰 도시 (San Diego·Seattle)\n'
      '    C = ["San Diego, CA", "San Francisco, CA", "San Jose, CA", "Seattle, WA", "Vancouver, BC", "Sacramento, CA", "Santa Ana, CA", "Spokane, WA",\n'
      '         "Tacoma, WA", "Stockton, CA", "San Bernardino, CA", "Reno, NV", "Salem, OR", "Santa Rosa, CA", "Salinas, CA"]; A = ["San Diego, CA", "Seattle, WA"]\n'
      + a2)
assert p.count(a2) == 1
p = p.replace(a2, b2)
open("geo/pick_cities.py", "w", encoding="utf-8", newline="\n").write(p)
print("ok")
