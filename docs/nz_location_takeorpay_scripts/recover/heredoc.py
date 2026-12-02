# -*- coding: utf-8 -*-
# heredoc.py <call file> <k> : print the k-th (0-based) heredoc body of a recorded Bash command (the lines between "<< 'TAG'" and the line "TAG").
import re, sys
t = open(sys.argv[1], encoding="utf-8").read().split("\n"); k = int(sys.argv[2]); bodies = []; i = 0
while i < len(t):
    m = re.search(r"<<\s*'?(\w+)'?\s*$", t[i]) or re.search(r"<<\s*'(\w+)'", t[i])
    if m:
        tag = m.group(1); j = i + 1; b = []
        while j < len(t) and t[j] != tag: b.append(t[j]); j += 1
        bodies.append("\n".join(b) + "\n"); i = j
    i += 1
sys.stdout.reconfigure(encoding="utf-8", newline="\n"); sys.stdout.write(bodies[k])
