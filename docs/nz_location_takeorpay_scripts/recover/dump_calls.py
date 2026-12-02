# -*- coding: utf-8 -*-
# 2026-12-02: dump (in time order) every tool call of the transcripts whose input writes to one of the target files: Write/Edit on the path,
#   or a Bash command containing a write pattern for the file name ("> path", ">> path", 'open("path", "w"', 'fn = "path"', cp/mv to it, sed -i on it).
#   Output: recover/calls/<n>_<file>_<tool>.txt with the full input, and an index.
import json, glob, os, re, sys
P = "C:/Users/user/.claude/projects/C--Users-user-robust-bilevel-network-games/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls"); os.makedirs(OUT, exist_ok=True)
TARGETS = sys.argv[1].split(",")
seen = set(); rows = []
for f in glob.glob(P + "*.jsonl"):
    for ln, line in enumerate(open(f, encoding="utf-8", errors="replace")):
        if not any(t in line for t in TARGETS): continue
        try: d = json.loads(line)
        except Exception: continue
        for c in (d.get("message") or {}).get("content") or []:
            if not isinstance(c, dict) or c.get("type") != "tool_use": continue
            if c.get("id") in seen: continue
            inp = c.get("input", {}); name = c.get("name"); s = json.dumps(inp, ensure_ascii=False)
            for t in TARGETS:
                if t not in s: continue
                fp = inp.get("file_path", "") or ""
                if name in ("Write", "Edit", "MultiEdit"):
                    if not fp.endswith(t): continue
                elif name == "Bash":
                    cmd = inp.get("command", ""); b = re.escape(t)
                    pats = [r">>?\s*\S*" + b, r"open\(\s*[\"'][^\"']*" + b + r"[\"']\s*,\s*[\"']w", r"fn\s*=\s*[\"'][^\"']*" + b, r"(cp|mv)\s+\S+\s+\S*" + b, r"sed -i[^|;&]*" + b,
                            r"[\"'][^\"']*" + b + r"[\"']\s*[),].*write", r"write_text|\.write\(" ]
                    if not any(re.search(p, cmd) for p in pats[:6]):
                        if not (re.search(b, cmd) and re.search(r"\.write\(", cmd)): continue
                else: continue
                seen.add(c.get("id")); rows.append((d.get("timestamp") or "", os.path.basename(f)[:8], ln, t, name, inp))
rows.sort(key=lambda r: (r[0], r[1], r[2]))
with open(os.path.join(OUT, "index.txt"), "w", encoding="utf-8") as fo:
    for k, (ts, sess, ln, t, name, inp) in enumerate(rows):
        fn = "%03d_%s_%s.txt" % (k, t.replace("/", "_"), name)
        open(os.path.join(OUT, fn), "w", encoding="utf-8").write(json.dumps(inp, ensure_ascii=False, indent=1) if name != "Bash" else inp.get("command", ""))
        fo.write("%s %s %s L%d %s %s %s\n" % (fn, ts, sess, ln, t, name, (inp.get("file_path") or inp.get("command", "")[:150]).replace("\n", " | ")))
print(open(os.path.join(OUT, "index.txt"), encoding="utf-8").read())
