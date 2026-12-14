"""Closed-loop evaluation of many state-input policies at once (no cameras; envs in subprocesses).

Spec (dict): run, task, init, cond in {std, nd3, nd6, nd10, un6}, noise_cm (test-time Gaussian noise std
on every rel input, independently at each policy query; 0 = none).
Episode: env.seed(1000*task + init); reset; set_init_state(init_states[init]); 5 zero-action steps;
if cond != std: re-apply the stored displacement plan for (task, init, cond) (10 settle steps; re-checked);
then up to 300 policy steps: predict 8 actions, execute the first 4, re-predict. success = env done flag.
Results are appended to a jsonl file (resumable by key).
"""
import os, json, time, zlib
import multiprocessing as mp
import numpy as np
import torch

MAX_STEPS = 300
EXEC = 4
COND_OBJ = {"std": None, "nd3": ("picked", 0.03), "nd6": ("picked", 0.06), "nd10": ("picked", 0.10),
            "un6": ("unneeded", 0.06)}


def spec_key(s):
    k = f"{s['run']}|{s['task']}|{s['init']}|{s['cond']}|{s.get('noise_cm', 0)}"
    return k if s.get("noise_kind", "iid") == "iid" else k + "|" + s["noise_kind"]


def _worker(remote, task_id, plans):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import warnings; warnings.filterwarnings("ignore")
    from .common import make_env, get_suite, StateReader
    from .displace import Displacer
    suite = get_suite()
    env = make_env(task_id, suite=suite, use_camera_obs=False)
    init_states = suite.get_task_init_states(task_id)
    env.seed(0); env.reset()
    # soft reset: same fixture/object sampling in _reset_internal without rebuilding the model (12x faster).
    # Verified bit-identical start states and trajectories vs hard reset (README, section 6).
    env.env.hard_reset = False
    rd = StateReader(env); dp = Displacer(env)
    while True:
        cmd, data = remote.recv()
        try:
            if cmd == "reset":
                idx, cond = data
                env.seed(1000 * task_id + idx)
                env.reset()
                env.set_init_state(init_states[idx])
                for _ in range(5):
                    env.step(np.zeros(7))
                info = dict(moved=None)
                if cond == "std":
                    # same 10 zero-action settle steps as a displaced start, so that std and moved starts differ
                    # only by the displacement (the arm's null-space joints drift slightly while settling)
                    for _ in range(10):
                        env.step(np.zeros(7))
                else:
                    p = plans.get(f"{task_id}|{idx}|{cond}")
                    if p is None or not p["feasible"]:
                        info["moved"] = "infeasible"
                    else:
                        ok, why, inf = dp.apply(p["obj"], np.array([p["dx"], p["dy"]]))
                        info["moved"] = dict(obj=p["obj"], dx=p["dx"], dy=p["dy"], recheck_ok=ok, recheck_reason=why, **inf)
                remote.send((rd.read()["raw"], info))
            elif cmd == "step":
                done, n = False, 0
                for a in data:
                    _, _, done, _ = env.step(a)
                    n += 1
                    if done:
                        break
                remote.send((rd.read()["raw"], bool(done), n))
            elif cmd == "close":
                env.close(); remote.close(); break
        except Exception:
            import traceback
            remote.send(("__error__", traceback.format_exc()))


class Evaluator:
    def __init__(self, workers_per_task, plans, tasks=range(10), threads=4):
        torch.set_num_threads(threads)
        ctx = mp.get_context("spawn")
        self.remotes, self.wtask = [], []
        tasks = list(tasks)
        wpt = workers_per_task if isinstance(workers_per_task, dict) else {t: workers_per_task for t in tasks}
        for t in tasks:
            for _ in range(wpt[t]):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, t, plans), daemon=True)
                p.start(); b.close()
                self.remotes.append(a); self.wtask.append(t)
        self.policies = {}

    def add_policy(self, run, model, info):
        lo, hi = np.array(info["action_norm"]["lo"], np.float32), np.array(info["action_norm"]["hi"], np.float32)
        from .policy import rel_columns_in_arm
        self.policies[run] = dict(model=model, cols=np.array(info["cols"]), mid=(hi + lo) / 2,
                                  half=np.maximum((hi - lo) / 2, 1e-6), relc=rel_columns_in_arm(info["arm"]))

    @torch.no_grad()
    def act(self, raws, specs, rngs):
        out = np.zeros((len(specs), 8, 7), np.float32)
        groups = {}
        for i, s in enumerate(specs):
            groups.setdefault(s["run"], []).append(i)
        for run, idx in groups.items():
            P = self.policies[run]
            x = np.stack([raws[i][P["cols"]] for i in idx]).astype(np.float32)
            for r, i in enumerate(idx):
                sig = specs[i].get("noise_cm", 0)
                if sig and specs[i].get("noise_kind", "iid") == "bias":
                    # per-episode constant offset: same draw at every query (RNG re-seeded from the episode key)
                    brng = np.random.default_rng(zlib.crc32(("bias|" + spec_key(specs[i])).encode()))
                    x[r, P["relc"]] += brng.normal(0, sig / 100.0, len(P["relc"])).astype(np.float32)
                elif sig:
                    x[r, P["relc"]] += rngs[i].normal(0, sig / 100.0, len(P["relc"])).astype(np.float32)
            a = P["model"](torch.as_tensor(x), torch.as_tensor([specs[i]["task"] for i in idx]).long()).numpy()
            out[idx] = np.clip(a, -1, 1) * P["half"] + P["mid"]
        return out

    def run(self, specs, out_path, log=print):
        """Event-driven loop: resets run asynchronously in the workers (LIBERO's reset rebuilds the MuJoCo model and takes
        seconds); every iteration batches the policy query over the workers that are ready to act."""
        from multiprocessing.connection import wait
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path):
                done.add(json.loads(line)["key"])
        todo = [s for s in specs if spec_key(s) not in done]
        log(f"eval: {len(specs)} specs, {len(todo)} to run, {len(self.remotes)} workers")
        queues = {t: [s for s in todo if s["task"] == t] for t in set(self.wtask)}
        fout = open(out_path, "a")
        state, pending = {}, {}            # pending[j] = "reset" | "step"
        t0 = time.time(); n_done = 0; last_log = t0
        conn2j = {id(r): j for j, r in enumerate(self.remotes)}

        def start(j):
            q = queues[self.wtask[j]]
            if not q:
                return False
            s = q.pop(0)
            self.remotes[j].send(("reset", (s["init"], s["cond"])))
            pending[j] = "reset"
            state[j] = dict(spec=s, steps=0, raw=None, info=None, t0=time.time(),
                            rng=np.random.default_rng(zlib.crc32(("noise|" + spec_key(s)).encode())))
            return True

        def finish(j, success):
            nonlocal n_done
            s = state.pop(j)
            rec = dict(key=spec_key(s["spec"]), **s["spec"], success=success, steps=s["steps"],
                       moved=s["info"]["moved"], wall_s=time.time() - s["t0"])
            fout.write(json.dumps(rec) + "\n"); n_done += 1
            start(j)

        for j in range(len(self.remotes)):
            start(j)
        while pending:
            ready = wait([self.remotes[j] for j in pending])
            to_act = []
            for r in ready:
                j = conn2j[id(r)]
                msg = r.recv()
                if isinstance(msg, tuple) and len(msg) == 2 and isinstance(msg[0], str) and msg[0] == "__error__":
                    raise RuntimeError(f"worker {j} task {self.wtask[j]}: {msg[1]}")
                kind = pending.pop(j)
                if kind == "reset":
                    state[j]["raw"], state[j]["info"] = msg
                    if state[j]["info"]["moved"] == "infeasible":
                        finish(j, None)
                    else:
                        to_act.append(j)
                else:
                    raw, succ, n = msg
                    s = state[j]; s["steps"] += n; s["raw"] = raw
                    if succ or s["steps"] >= MAX_STEPS:
                        finish(j, bool(succ))
                    else:
                        to_act.append(j)
            if to_act:
                acts = self.act([state[j]["raw"] for j in to_act], [state[j]["spec"] for j in to_act],
                                [state[j]["rng"] for j in to_act])
                for k, j in enumerate(to_act):
                    self.remotes[j].send(("step", acts[k][:min(EXEC, MAX_STEPS - state[j]["steps"])]))
                    pending[j] = "step"
            if time.time() - last_log > 60:
                fout.flush(); last_log = time.time()
                rate = n_done / (time.time() - t0)
                left = sum(len(q) for q in queues.values()) + len(state)
                log(f"  {n_done} done, {rate:.2f} ep/s, {left} left, eta {left / max(rate, 1e-6) / 60:.0f} min")
        fout.close()
        log(f"eval finished: {n_done} episodes in {time.time() - t0:.0f}s")
        return dict(n=n_done, wall_s=time.time() - t0)

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
