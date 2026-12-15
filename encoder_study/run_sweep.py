# Job pool driver: runs train_bc.py jobs across GPUs, N concurrent per GPU, skipping finished runs.
# usage: python run_sweep.py <per_gpu> <gpus,comma> <spec>   spec = "encs:tasks|all:demos:seeds"  e.g. "dinov2_b,clip_b16:all:10:1,2"
import os, sys, time, subprocess, itertools
from common import TASKS, ENCODERS, TARGET, irrelevant
per_gpu, gpus = int(sys.argv[1]), [int(g) for g in sys.argv[2].split(',')]
jobs = []
for spec in sys.argv[3:]:
    parts = spec.split(':'); encs, tasks, demos, seeds = parts[:4]; perturbs = parts[4].split(',') if len(parts) > 4 else ['none']
    encs = list(ENCODERS) + ['oracle'] if encs == 'all' else encs.split(',')
    tasks = TASKS if tasks == 'all' else tasks.split(',')
    for s in seeds.split(','):
        for e in encs:
            for t in tasks:
                for pb in perturbs:
                    if pb.endswith('_target') or pb == 'target_jitter':
                        if TARGET[t] is None: continue
                    if 'irrel' in pb and not irrelevant(t): continue  # e.g. LIBERO-10 'put both moka pots on the stove'
                    if e == 'oracle_task' and (pb.endswith('_other') or pb.endswith('_irrel')): continue  # no such input dims
                    jobs.append((e, t, demos, s, pb))
_LP = os.environ.get('LP_CATEGORY', '')
_AUG = os.environ.get('AUG', '') + (f"r{os.environ['AUG_REP']}" if os.environ.get('AUG_REP', '1') != '1' else '')
_EXTRA = os.environ.get('TAG_EXTRA', '')  # e.g. _mtrr for the strong (multitask, re-rendered) setting
def tag(pb): return _EXTRA + ('' if pb == 'none' else f'_p-{pb}') + (f"_lp-{_LP.lower().replace(' ', '')}" if _LP else '') + (f'_aug-{_AUG}' if _AUG else '')
RUNS, LOGS = os.environ.get('E442_RUNS', 'runs'), os.environ.get('E442_LOGS', 'logs'); os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
# done = result in the shared runs/ dir, in this job's RUNS dir, or listed in runs_done.txt (results already packed into out/*.tar)
_done = set(open('runs_done.txt').read().split()) if os.path.exists('runs_done.txt') else set()
def _name(j): return f"{j[0]}{tag(j[4])}_{j[1]}_d{j[2]}_s{j[3]}"
jobs = [j for j in jobs if _name(j) not in _done and not any(os.path.exists(f"{r}/{_name(j)}/result.json") for r in ('runs', RUNS))]
print(f"{len(jobs)} jobs, {per_gpu} per GPU on {gpus}", flush=True)
running = {g: [] for g in gpus}   # g -> [(Popen, job)]
# YIELD=1 (shared lab box, e.g. iral): never share a GPU with another user. Every ~30 s: if any other user's process is
# on GPU g, kill our runs there (they go back to the queue) and launch nothing on g until it is free again.
# Anyone can stop the whole sweep with `touch $STOP_FILE` (default /data/lyd/STOP); finished runs are kept.
YIELD = os.environ.get('YIELD') == '1'; STOP_FILE = os.environ.get('STOP_FILE', '/data/lyd/STOP')
ME = os.environ.get('USER') or os.getlogin(); busy = set(); last_chk = 0
def others_on_gpus():
    q = lambda a: subprocess.run(['nvidia-smi', f'--query-{a}', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    idx = {u.strip(): int(i) for i, u in (l.split(',') for l in q('gpu=index,uuid').splitlines() if l.strip())}
    out = set()
    for l in q('compute-apps=gpu_uuid,pid').splitlines():
        if not l.strip(): continue
        u, pid = [x.strip() for x in l.split(',')]
        user = subprocess.run(['ps', '-o', 'user=', '-p', pid], capture_output=True, text=True).stdout.strip()
        if user != ME: out.add(idx.get(u, -1))   # unknown owner (e.g. container) counts as someone else
    return out
def kill_gpu(g):
    for p, j in running[g]:
        if p.poll() is None: p.kill(); p.wait()
        queue.insert(0, j)
    running[g] = []
def launch(j, g):
    e, t, d, s, pb = j
    log = open(f"{LOGS}/run_{e}{tag(pb)}_{t}_d{d}_s{s}.log", 'w')
    env = dict(os.environ, PERTURB=pb, RUN_TAG=tag(pb))
    if len(gpus) > 1: env['CUDA_VISIBLE_DEVICES'] = str(g)  # single-GPU (e.g. Slurm job): keep the scheduler's assignment
    return subprocess.Popen([sys.executable, 'train_bc.py', e, t, d, os.environ.get('NEVAL', '20'), s], stdout=log, stderr=subprocess.STDOUT, env=env), j
queue = list(jobs); t0 = time.time(); done = 0
while queue or any(running.values()):
    if YIELD and os.path.exists(STOP_FILE):
        for g in gpus: kill_gpu(g)
        print(f"STOP file {STOP_FILE} found: killed all runs, exiting ({len(queue)} left)", flush=True); sys.exit(3)
    if YIELD and time.time() - last_chk > 30:
        last_chk = time.time(); nb = others_on_gpus() & set(gpus)
        for g in nb - busy: kill_gpu(g); print(f"GPU {g}: another user started a process -> yielded", flush=True)
        for g in busy - nb: print(f"GPU {g}: free again -> resuming", flush=True)
        busy = nb
    for g in gpus:
        running[g] = [(p, j) for p, j in running[g] if p.poll() is None]
        while queue and len(running[g]) < per_gpu and g not in busy:
            running[g].append(launch(queue.pop(0), g))
    time.sleep(5)
    nd = len(jobs) - len(queue) - sum(len(v) for v in running.values())
    if nd != done:
        done = nd; print(f"{done}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
miss = [_name(j) for j in jobs if not os.path.exists(f"{RUNS}/{_name(j)}/result.json")]
print(f"SWEEP_DONE: {len(jobs) - len(miss)}/{len(jobs)} runs wrote result.json" + (f"; MISSING e.g. {miss[:3]}" if miss else ""), flush=True)
