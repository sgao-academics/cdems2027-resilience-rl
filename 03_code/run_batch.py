# -*- coding: utf-8 -*-
"""run_batch.py — launch a list of PPO training jobs as parallel subprocesses.

Usage:  python run_batch.py jobs.json
jobs.json: list of dicts, each with keys
    tag, seed, [reveal(bool)], [params(dict)], [total_steps], [hidden], [rshift],
    [init_ckpt], [env_seed_offset]
Logs: 05_results/logs/<tag>_seed<k>.log
"""
import os, sys, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
LOG = os.path.join(ROOT, "05_results", "logs")
os.makedirs(LOG, exist_ok=True)

WORKER = r'''
import os, sys, json
sys.path.insert(0, os.environ["CDEMS_CODE"])
import torch
torch.set_num_threads(int(os.environ.get("CDEMS_THREADS", "4")))
from env import Params
from train_ppo import train
job = json.loads(os.environ["CDEMS_JOB"])
p = Params()
for k, v in (job.get("params") or {}).items():
    setattr(p, k, v)
if p.L_slow_dis > p.Lmax:
    p.Lmax = int(p.L_slow_dis)
ck = job.get("init_ckpt")
if ck and not os.path.isabs(ck):
    ck = os.path.join(os.path.dirname(os.environ["CDEMS_CODE"]), ck)
train(seed=job["seed"], total_steps=job.get("total_steps", 600000),
      tag=job["tag"], hidden=job.get("hidden", 128), rshift=job.get("rshift", 150),
      init_ckpt=ck, reveal=job.get("reveal", False), p=p,
      env_seed_offset=job.get("env_seed_offset", 0), verbose=True,
      log_std=job.get("log_std"), ent=job.get("ent", 0.01), lr=job.get("lr", 3e-4),
      bias_shift=job.get("bias_shift"))
'''


def run(job):
    tag, seed = job["tag"], job["seed"]
    ck = os.path.join(ROOT, "05_results", tag, "ppo_seed%d.pt" % seed)
    if os.path.exists(ck):
        return "skip %s seed%d" % (tag, seed)
    logp = os.path.join(LOG, "%s_seed%d.log" % (tag, seed))
    env = dict(os.environ)
    env["CDEMS_CODE"] = BASE
    env["CDEMS_JOB"] = json.dumps(job)
    env["CDEMS_THREADS"] = "4"
    with open(logp, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-c", WORKER], env=env,
                             stdout=fh, stderr=subprocess.STDOUT,
                             creationflags=0x08000000)
        rc = p.wait()
    return "%s seed%d rc=%d" % (tag, seed, rc)


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1]))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        for msg in ex.map(run, jobs):
            print(msg, "t=%.0fs" % (time.time() - t0), flush=True)
    print("all done in %.0fs" % (time.time() - t0))
