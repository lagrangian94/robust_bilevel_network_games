# -*- coding: utf-8 -*-
# 2026-12-02: list every tool call in the Claude Code transcripts that created or changed the files deleted from %TEMP% by Storage Sense.
import json, glob, os, sys
P = "C:/Users/user/.claude/projects/C--Users-user-robust-bilevel-network-games/"
TARGETS = sys.argv[1].split(",")
out = []
for f in glob.glob(P + "*.jsonl"):
    for ln, line in enumerate(open(f, encoding="utf-8", errors="replace")):
        if not any(t in line for t in TARGETS): continue
        try: d = json.loads(line)
        except Exception: continue
        msg = d.get("message") or {}
        cont = msg.get("content")
        if not isinstance(cont, list): continue
        for c in cont:
            if c.get("type") != "tool_use": continue
            inp = c.get("input", {}); name = c.get("name")
            s = json.dumps(inp, ensure_ascii=False)
            hit = [t for t in TARGETS if t in s]
            if not hit: continue
            fp = inp.get("file_path", "")
            if name in ("Write", "Edit", "MultiEdit") and not any(fp.endswith(t) for t in TARGETS): continue
            if name == "Bash":
                cmd = inp.get("command", "")
                if not any(k in cmd for k in ("cp ", "mv ", "sed -i", "cat >", "> ", "tee ", "python")): continue
            out.append((d.get("timestamp", ""), os.path.basename(f)[:8], ln, name, fp or inp.get("command", "")[:300].replace("\n", " | "), c.get("id")))
for o in sorted(out): print("%s %s L%-6d %-6s %s" % o[:5])
