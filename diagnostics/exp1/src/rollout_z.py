"""Closed-loop LIBERO-Goal evaluation of many z-policies at once (one CUDA process; envs in subprocesses).

Episode spec (dict, hashable key): policy run, task, init_idx, move=(kind, dist_cm, objset) or None,
erase=name or None. kind: 'un' (one unneeded movable object) or 'nd' (one needed movable object).
Displacement: after reset + set_init_state, one candidate object (chosen by a seeded RNG that depends
only on task/init/move, NOT on the policy -> every policy sees the identical scene) is shifted by
exactly dist_cm in a random direction; directions/objects are resampled until no penetration and the
object stays on the table. Then 5 zero-action settling steps, then up to MAX_STEPS policy steps
(8-action chunk, first 4 executed). Results are appended to a jsonl file (resumable).
"""
import os, collections, sys, json, time, zlib
import multiprocessing as mp
import numpy as np
import torch

sys.path.insert(0, os.path.expandvars("$REPO/phase0")); sys.path.insert(0, os.path.expandvars("$REPO/exp1"))
from src.common import TASKS, CAMERAS, ENV_OBS_KEYS, orient  # noqa: E402

MAX_STEPS = 300
EXEC = 4


def spec_key(s):
    m = s.get("move"); e = s.get("erase")
    return f"{s['run']}|{s['task']}|{s['init']}|{'-'.join(map(str, m)) if m else 'std'}|{e or 'none'}"


def move_rng(task, init, move, base_seed):
    return np.random.default_rng(zlib.crc32(f"{base_seed}|{task}|{init}|{move}".encode()))


def _worker(remote, task_id, gpu_id):
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    from src.common import make_env, get_suite
    from src.scene import Scene, NEEDED, unneeded, random_dir
    suite = get_suite()
    env = make_env(task_id, suite=suite)
    init_states = suite.get_task_init_states(task_id)
    scene = None
    ee_close = None

    def imgs(obs):
        return np.stack([orient(obs[ENV_OBS_KEYS[c]]) for c in CAMERAS])

    while True:
        cmd, data = remote.recv()
        try:
            if cmd == "reset":
                seed, idx, move, base_seed = data
                env.seed(seed)
                env.reset()
                obs = env.set_init_state(init_states[idx])
                if scene is None:
                    scene = Scene(env)
                info = dict(moved=None)
                ee_close = None
                if move is not None:
                    kind, dist, objset = move
                    cands = list(NEEDED[task_id]) if kind == "nd" else unneeded(task_id)
                    if objset:
                        cands = [o for o in cands if o in objset.split("+")]
                    rng = move_rng(task_id, idx, tuple(move), base_seed)
                    sim = scene.sim
                    s0 = sim.get_state().flatten().copy()
                    order = list(rng.permutation(cands)) if cands else []
                    done = False
                    for o in order:
                        for k in range(60):
                            d = dist / 100.0 * random_dir(rng)
                            sim.set_state_from_flattened(s0)
                            scene.apply_shifts({o: d})
                            if not scene.collides([o]):
                                info["moved"] = dict(obj=o, dx=float(d[0]), dy=float(d[1]), tries=k + 1)
                                done = True
                                break
                        if done:
                            break
                    if not done:
                        sim.set_state_from_flattened(s0); sim.forward()
                        info["moved"] = "infeasible"
                    obs = env.env._get_observations(force_update=True)
                for _ in range(5):
                    obs, _, _, _ = env.step(np.zeros(7))
                remote.send((imgs(obs), info))
            elif cmd == "step":
                done, n = False, 0
                _t = time.time()
                for a in data:
                    if ee_close is None and a[6] > 0:   # first close-gripper command (EXP2 definition)
                        sim_ = scene.sim
                        ee_close = sim_.data.site_xpos[sim_.model.site_name2id("gripper0_grip_site")].tolist()
                    obs, _, done, _ = env.step(a)
                    n += 1
                    if done:
                        break
                _ws = time.time() - _t
                remote.send((imgs(obs), bool(done), n, _ws, ee_close))
            elif cmd == "close":
                env.close(); remote.close(); break
        except Exception as ex:  # report and keep the worker alive
            import traceback
            remote.send(("__error__", traceback.format_exc()))


class Evaluator:
    def __init__(self, workers_per_task=2, gpu_id=0, enc_name="dinov2", tasks=range(10)):
        from src.encoders import build_encoder
        self.enc = build_encoder(enc_name)
        ctx = mp.get_context("spawn")
        self.remotes, self.wtask = [], []
        for t in tasks:
            for _ in range(workers_per_task):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, t, gpu_id), daemon=True)
                p.start(); b.close()
                self.remotes.append(a); self.wtask.append(t)
        self.policies, self.erasers = {}, {}

    @torch.no_grad()
    def encode(self, imgs_list):
        from src.encoders import encode_images
        from src.scene import z_from_encoder_out
        x = np.concatenate(imgs_list)                    # [N*2, H, W, 3]
        out = encode_images(self.enc, x)
        return z_from_encoder_out(out["grid"], out["glob"])   # [N, 4D] fp32 cuda

    def add_policy(self, run):
        from src.zpolicy import load_zpolicy
        m, an, cfg = load_zpolicy(run, device="cuda")
        lo, hi = np.array(an["lo"], np.float32), np.array(an["hi"], np.float32)
        self.policies[run] = (m, (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-6))

    def add_eraser(self, name, fn):
        self.erasers[name] = fn

    @torch.no_grad()
    def act(self, z, items):
        """z [N,D] cuda; items list of specs -> actions [N, K, 7]"""
        out = np.zeros((len(items), 8, 7), np.float32)
        groups = {}
        for i, s in enumerate(items):
            groups.setdefault((s["run"], s.get("erase")), []).append(i)
        for (run, er), idx in groups.items():
            zz = z[idx]
            if er:
                zz = self.erasers[er](zz)
            m, mid, half = self.policies[run]
            a = m(zz, torch.as_tensor([items[i]["task"] for i in idx], device="cuda")).float().cpu().numpy()
            out[idx] = np.clip(a, -1, 1) * half + mid
        return out

    def run(self, specs, out_path, base_seed=0, log=print):
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path):
                done.add(json.loads(line)["key"])
        todo = [s for s in specs if spec_key(s) not in done]
        log(f"eval: {len(specs)} specs, {len(todo)} to run")
        queues = {t: [s for s in todo if s["task"] == t] for t in set(self.wtask)}
        fout = open(out_path, "a")
        state = {}
        t0 = time.time(); n_done = 0
        prof = collections.defaultdict(float)

        def start(j):
            q = queues[self.wtask[j]]
            if not q:
                return False
            s = q.pop(0)
            self.remotes[j].send(("reset", (base_seed + 1000 * s["task"] + s["init"], s["init"], s.get("move"), base_seed)))
            state[j] = dict(spec=s, steps=0, obs=None, info=None, pending=True)
            return True

        def recv(j):
            r = self.remotes[j].recv()
            if isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], str) and r[0] == "__error__":
                raise RuntimeError(f"worker {j} task {self.wtask[j]}: {r[1]}")
            return r

        from multiprocessing.connection import wait as mpwait
        for j in range(len(self.remotes)):
            start(j)
        while state:
            # asynchronous resets: collect those that are ready; block only if nothing else can run
            pend = [j for j in state if state[j]["pending"]]
            if pend:
                _t = time.time()
                ready = [j for j in pend if self.remotes[j].poll()]
                if not ready and len(pend) == len(state):
                    conns = mpwait([self.remotes[j] for j in pend])
                    ready = [j for j in pend if self.remotes[j] in conns]
                for j in ready:
                    obs, info = recv(j)
                    if info["moved"] == "infeasible":
                        s = state.pop(j)
                        rec = dict(key=spec_key(s["spec"]), **s["spec"], success=None, steps=0, moved="infeasible")
                        fout.write(json.dumps(rec) + "\n"); n_done += 1
                        start(j)
                        continue
                    state[j].update(obs=obs, info=info, pending=False)
                prof["reset_wait"] += time.time() - _t
            if not state:
                break
            if not any(not v["pending"] for v in state.values()):
                continue
            js = sorted(j for j in state if not state[j]["pending"])
            _t = time.time()
            z = self.encode([state[j]["obs"] for j in js]); torch.cuda.synchronize()
            prof["encode"] += time.time() - _t; _t = time.time()
            acts = self.act(z, [state[j]["spec"] for j in js])
            prof["act"] += time.time() - _t; prof["iters"] += 1; prof["batch"] += len(js)
            _tw = time.time()
            for k, j in enumerate(js):
                n_left = MAX_STEPS - state[j]["steps"]
                self.remotes[j].send(("step", acts[k][:min(EXEC, n_left)]))
            for k, j in enumerate(js):
                obs, succ, n, ws, eec = recv(j)
                if eec is not None and state[j].get("ee_close") is None:
                    state[j]["ee_close"] = eec
                prof["worker_step"] += ws; prof["steps"] += n
                s = state[j]; s["steps"] += n; s["obs"] = obs
                if succ or s["steps"] >= MAX_STEPS:
                    rec = dict(key=spec_key(s["spec"]), **s["spec"], success=bool(succ), steps=s["steps"],
                               moved=s["info"]["moved"], ee_close=s.get("ee_close"))
                    fout.write(json.dumps(rec) + "\n"); n_done += 1
                    del state[j]
                    start(j)
            prof["step_wall"] += time.time() - _tw
            if n_done and n_done % 200 < len(js) and time.time() - t0 > 5:
                fout.flush()
                rate = n_done / (time.time() - t0)
                left = sum(len(q) for q in queues.values()) + len(state)
                log(f"  {n_done} done, {rate:.2f} ep/s, {left} left, eta {left / max(rate, 1e-6) / 60:.0f} min")
                it = max(prof["iters"], 1)
                log("  prof/iter ms: " + " ".join(f"{k}={1000 * prof[k] / it:.1f}" for k in ["encode", "act", "step_wall", "reset_wait"])
                    + f" batch={prof['batch'] / it:.1f} worker_step_ms_per_simstep={1000 * prof['worker_step'] / max(prof['steps'], 1):.1f}"
                    + f" wall_per_iter={1000 * (time.time() - t0) / it:.1f}")
        fout.close()
        it = max(prof["iters"], 1)
        log(f"eval finished: {n_done} episodes in {time.time() - t0:.0f}s; prof/iter ms: "
            + " ".join(f"{k}={1000 * prof[k] / it:.1f}" for k in ["encode", "act", "step_wall", "reset_wait"])
            + f" batch={prof['batch'] / it:.1f} worker_ms_per_simstep={1000 * prof['worker_step'] / max(prof['steps'], 1):.1f}"
            + f" wall_per_iter={1000 * (time.time() - t0) / it:.1f} iters={it}")

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
