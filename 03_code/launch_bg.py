# -*- coding: utf-8 -*-
"""_launch_bg.py <jobs.json> <concurrency> <logfile> — spawn run_batch.py detached (no window)."""
import os, sys, subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
jobs = sys.argv[1]
conc = sys.argv[2] if len(sys.argv) > 2 else "4"
log = sys.argv[3] if len(sys.argv) > 3 else os.path.join(BASE, "_batch.log")
log = os.path.join(BASE, log) if not os.path.isabs(log) else log
fh = open(log, "w", encoding="utf-8")
p = subprocess.Popen([sys.executable, "-u", os.path.join(BASE, "run_batch.py"), jobs, conc],
                     stdout=fh, stderr=subprocess.STDOUT, creationflags=0x08000000)
print("launched pid", p.pid, "log", log)
