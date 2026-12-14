"""Closed-loop LIBERO-Goal evaluation with parallel subprocess envs.

Protocol (fixed for every condition): for each task, init-state indices 0..9 from
benchmark.get_task_init_states(task_id); env.seed(base_seed + 1000*task + idx) then env.reset()
(fixture placement is randomised by numpy's global RNG at reset), set_init_state, 5 zero-action
settling steps (as in LIBERO's own evaluator), then up to 600 policy steps; success = env success
flag (LIBERO's step() returns done = _check_success()).
Policy: predict a K=8 chunk, execute the first 4 actions, replan.
Images go through common.orient -> encoders.encode_images (identical to the feature cache), then an
optional `intervention(tokens)` hook (e.g. projection) before the policy.
"""
import os, time, json
import multiprocessing as mp
import numpy as np
import torch

from .common import make_env, get_suite, orient, ENV_OBS_KEYS, CAMERAS, TASKS


def encode_obs_batch(enc, obs_list):
    """obs_list: list of raw env observation dicts -> dict(grid [N,2,64,D], glob [N,2,D]) fp32."""
    from .encoders import encode_images
    N = len(obs_list)
    imgs = np.stack([orient(o[ENV_OBS_KEYS[c]]) for o in obs_list for c in CAMERAS])   # [N*2,H,W,3]
    out = encode_images(enc, imgs)
    D = out["grid"].shape[-1]
    return dict(grid=out["grid"].view(N, 2, 64, D), glob=out["glob"].view(N, 2, D))


# ----------------------------------------------------------------------------- worker
def _worker(remote, task_id, gpu_id, want_gt, gt_stats):
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    import numpy as np
    from .gt import GTReader, GROUPS, task_masks
    suite = get_suite()
    env = make_env(task_id, suite=suite)
    init_states = suite.get_task_init_states(task_id)
    task = TASKS[task_id]
    reader = GTReader(env) if want_gt else None
    masks = task_masks(task)

    def pack(obs):
        d = {k: obs[k] for k in ENV_OBS_KEYS.values()}
        if want_gt:
            r = reader.read(task)
            d["gt"] = np.concatenate([((r[g] - gt_stats[g][0]) / gt_stats[g][1]) * masks[g] for g in GROUPS]).astype(np.float32)
        return d

    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            seed, idx = data
            env.seed(seed)
            env.reset()
            obs = env.set_init_state(init_states[idx])
            for _ in range(5):
                obs, _, _, _ = env.step(np.zeros(7))
            remote.send(pack(obs))
        elif cmd == "step":
            actions, record = data
            frames, done, n = [], False, 0
            for a in actions:
                obs, _, done, _ = env.step(a)
                n += 1
                if record:
                    frames.append(np.concatenate([orient(obs[ENV_OBS_KEYS[c]]) for c in CAMERAS], 1))
                if done:
                    break
            remote.send((pack(obs), bool(done), n, frames))
        elif cmd == "close":
            env.close(); remote.close(); break


class EnvPool:
    def __init__(self, jobs, gpu_id=0, want_gt=False, gt_stats=None):
        """jobs: list of (task_id, [init idx...]); one subprocess per job."""
        ctx = mp.get_context("spawn")
        self.remotes, self.procs, self.jobs = [], [], jobs
        for tid, _ in jobs:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, tid, gpu_id, want_gt, gt_stats), daemon=True)
            p.start(); b.close()
            self.remotes.append(a); self.procs.append(p)

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=30)


def run_eval(policy_fn, n_envs=20, n_init=10, max_steps=600, exec_steps=4, base_seed=0, gpu_id=0,
             want_gt=False, gt_stats=None, video_dir=None, n_fail_videos=2, tasks=None, log=print):
    """policy_fn(list_of_packed_obs, task_ids np.array) -> np.array [N, >=exec_steps, 7] raw actions.
    Returns dict with per-episode and per-task results."""
    tasks = list(range(len(TASKS))) if tasks is None else tasks
    episodes = [(t, i) for t in tasks for i in range(n_init)]
    # split episodes into n_envs jobs, each job = one task's contiguous init indices
    per_task = max(1, n_envs // len(tasks))
    jobs = []
    for t in tasks:
        idxs = list(range(n_init))
        for k in range(per_task):
            sub = idxs[k::per_task]
            if sub:
                jobs.append((t, sub))
    pool = EnvPool(jobs, gpu_id=gpu_id, want_gt=want_gt, gt_stats=gt_stats)
    queues = [list(sub) for _, sub in jobs]
    results, fail_videos_saved = [], 0
    state = {}
    t_start = time.time()

    def start(j):
        idx = queues[j].pop(0)
        tid = jobs[j][0]
        pool.remotes[j].send(("reset", (base_seed + 1000 * tid + idx, idx)))
        state[j] = dict(task=tid, idx=idx, steps=0, t0=time.time(), frames=[] if video_dir else None, obs=None)

    for j in range(len(jobs)):
        start(j)
    for j in range(len(jobs)):
        state[j]["obs"] = pool.remotes[j].recv()
    while state:
        act_js = sorted(state.keys())
        acts = policy_fn([state[j]["obs"] for j in act_js], np.array([state[j]["task"] for j in act_js]))
        for k, j in enumerate(act_js):
            n_left = max_steps - state[j]["steps"]
            pool.remotes[j].send(("step", (acts[k][:min(exec_steps, n_left)], video_dir is not None)))
        for k, j in enumerate(act_js):
            obs, done, n, frames = pool.remotes[j].recv()
            s = state[j]
            s["steps"] += n; s["obs"] = obs
            if video_dir is not None:
                s["frames"] += frames
            if done or s["steps"] >= max_steps:
                rec = dict(task=s["task"], init_idx=s["idx"], success=bool(done), steps=s["steps"],
                           wall_s=time.time() - s["t0"])
                results.append(rec)
                if video_dir is not None and not done and fail_videos_saved < n_fail_videos:
                    import imageio
                    os.makedirs(video_dir, exist_ok=True)
                    imageio.mimsave(os.path.join(video_dir, f"fail_task{s['task']}_init{s['idx']}.mp4"),
                                    s["frames"], fps=20)
                    fail_videos_saved += 1
                del state[j]
                if queues[j]:
                    start(j)
                    state[j]["obs"] = pool.remotes[j].recv()
        if len(results) % 20 == 0 and results:
            pass
    pool.close()
    total = time.time() - t_start
    per_task = {}
    for t in tasks:
        r = [x for x in results if x["task"] == t]
        per_task[t] = dict(name=TASKS[t], success_rate=float(np.mean([x["success"] for x in r])), n=len(r))
    out = dict(mean_success=float(np.mean([x["success"] for x in results])), per_task=per_task,
               episodes=sorted(results, key=lambda x: (x["task"], x["init_idx"])),
               total_wall_s=total, mean_episode_wall_s=float(np.mean([x["wall_s"] for x in results])),
               env_steps=int(sum(x["steps"] for x in results)), n_envs=len(jobs), base_seed=base_seed)
    log(f"eval done: mean success {out['mean_success']:.3f}  wall {total:.0f}s")
    return out


def make_visual_policy_fn(policy, enc, action_norm, device="cuda", intervention=None):
    @torch.no_grad()
    def fn(obs_list, task_ids):
        tok = encode_obs_batch(enc, obs_list)["grid"]
        if intervention is not None:
            tok = intervention(tok)
        out = policy(tok, torch.as_tensor(task_ids, device=device)).float().cpu().numpy()
        return action_norm.denorm(out)
    return fn


def make_oracle_policy_fn(policy, action_norm, device="cuda"):
    @torch.no_grad()
    def fn(obs_list, task_ids):
        gt = torch.as_tensor(np.stack([o["gt"] for o in obs_list]), device=device)
        out = policy(gt, torch.as_tensor(task_ids, device=device)).float().cpu().numpy()
        return action_norm.denorm(out)
    return fn
