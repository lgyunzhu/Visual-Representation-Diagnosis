# Frozen-feature BC policy with action chunking: train on N demos of one task, evaluate in sim.
# usage: python train_bc.py <encoder> <task> <n_demos> <n_eval_episodes> [seed]
import os, re, sys, time, json, numpy as np, torch, torch.nn as nn
os.environ.setdefault('MUJOCO_GL', 'egl')
from common import *
en, task, ndemo, neval = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
CH, EXEC, STEPS, BS = 10, 5, 4000, 256  # MAXT (eval step limit) comes from common, per suite
ORACLE = en.startswith("oracle")  # oracle = all object positions + proprio; oracle_task = target object only + proprio
OBJ_IN = OBJS if en == "oracle" else RELEVANT[task]  # oracle_task sees only task-relevant objects (target + destination)
proj_info = []
NOISE = float(os.environ.get("FEAT_NOISE", "0.01" if ORACLE else "0.1"))
QUAT = os.environ.get("ORACLE_QUAT", "0") == "1"
# PERTURB: none | {target,other,irrel}_jitter | {other,irrel}_large | {proj,inlp,rand}_{target,other,irrel,eef}
#   other = every non-target object; irrel = objects that are neither target nor destination (see common.RELEVANT)
PERTURB = os.environ.get("PERTURB", "none")
INLP_ROUNDS = int(os.environ.get("INLP_ROUNDS", "30"))
torch.manual_seed(seed); np.random.seed(seed)
TAG = os.environ.get("RUN_TAG", "")
OUT = os.path.join(os.environ.get("E442_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")), f"{en}{TAG}_{task}_d{ndemo}_s{seed}"); os.makedirs(OUT, exist_ok=True)  # E442_RUNS: node-local in Slurm jobs (scratch file quota)

# Strong setting (env): MT=1 one multitask policy over all TASKS (task one-hot input; trained once per encoder/seed and
# cached, every eval run loads it); RR=1 train on live re-renders of the demos (aug/<enc>/<task>_rr.npz, same renderer as
# eval -> no stored-vs-render gap); PROPRIO=0 drop joint/gripper readings from the input.
MT, RR, PROPRIO = os.environ.get('MT') == '1', os.environ.get('RR') == '1', os.environ.get('PROPRIO', '1') == '1'
# PM=1: per camera use [summary token, patch-mean] (teammates' z); implemented by widening agent_cls/eih_cls in place
PM = os.environ.get('PM') == '1'
if MT: STEPS, BS = int(os.environ.get('STEPS', '30000')), 512
if ORACLE:
    assert not MT, 'oracle is single-task only'
    F = np.load(f"{FEAT}/dinov2_b/{task}.npz"); S = np.load(f"{STATE}/{task}.npz")
    assert (F['demo'] == S['demo']).all() and (F['frame'] == S['frame']).all()
    def feats(F, idx, tk=None):
        q = [S[f'{o}_quat'][idx] for o in OBJ_IN] if QUAT else []
        return np.c_[np.concatenate([S[f'{o}_pos'][idx] for o in OBJ_IN] + q + [S['eef_pos'][idx]], 1), S['joint_pos'][idx], S['gripper_qpos'][idx]]
    def obs_vec(obs):
        q = tuple(obs[f'{o}_quat'] for o in OBJ_IN) if QUAT else ()
        return np.concatenate(tuple(obs[f'{o}_pos'] for o in OBJ_IN) + q + (obs['robot0_eef_pos'], obs['robot0_joint_pos'], obs['robot0_gripper_qpos']))
else:
    def load_F(tk):
        F = dict(np.load(f"{FEAT}/{en}/{tk}.npz"))
        if RR:
            R_ = np.load(f"{ROOT}/aug/{en}/{tk}_rr.npz")
            assert len(R_['demo']) == len(F['demo']) and (R_['demo'] == F['demo']).all() and (R_['frame'] == F['frame']).all(), 'rr must cover every demo frame'
            F['agent_cls'], F['eih_cls'] = R_['agent_cls'], R_['eih_cls']
            if PM: F['agent_pm'], F['eih_pm'] = R_['agent_pm'], R_['eih_pm']
        if PM: F['agent_cls'], F['eih_cls'] = np.c_[F['agent_cls'], F['agent_pm']], np.c_[F['eih_cls'], F['eih_pm']]
        return F
    F = load_F(task)
    def feats(F, idx, tk=task):
        parts = [F['agent_cls'][idx], F['eih_cls'][idx]]
        if PROPRIO: parts += [F['joint_pos'][idx], F['gripper_qpos'][idx]]
        if MT: oh = np.zeros((len(idx), len(TASKS)), np.float32); oh[:, TASKS.index(tk)] = 1; parts.append(oh)
        return np.concatenate(parts, 1).astype(np.float32)
AUG, AUG_REP = os.environ.get('AUG', ''), int(os.environ.get('AUG_REP', '1'))

def build_xy(F, tk):
    X, Y = [], []
    for di in range(ndemo):
        idx = np.where(F['demo'] == di)[0]; A = F['actions'][idx]; T = len(idx)
        Ach = np.stack([A[np.minimum(np.arange(t, t + CH), T - 1)] for t in range(T)])  # [T,CH,7], pad with last action
        X.append(feats(F, idx, tk)); Y.append(Ach.reshape(T, -1))
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    # AUG: add counterfactual re-renders of the training demos (irrelevant objects displaced, same actions/proprio) to the
    # BC training set; AUG_REP repeats them (sample-count control). Standardization stays the original-data statistics.
    Xa_, Ya_ = [], []
    if AUG and not ORACLE:
        assert not PM, 'AUG files have no patch-mean features'
        A = np.load(f"{ROOT}/aug/{en}/{tk}_{AUG}.npz"); keep = A['demo'] < ndemo
        pos = {}; k = 0
        for di in range(ndemo):
            for fr in F['frame'][F['demo'] == di]: pos[(di, int(fr))] = k; k += 1
        rows = np.array([pos[(int(d), int(fr))] for d, fr in zip(A['demo'][keep], A['frame'][keep])])
        C0 = F['agent_cls'].shape[1]
        Xa = X[rows].copy(); Xa[:, :C0] = A['agent_cls'][keep]; Xa[:, C0:2 * C0] = A['eih_cls'][keep]
        Xa_, Ya_ = [Xa] * AUG_REP, [Y[rows]] * AUG_REP
        print(f'aug {tk} {AUG} x{AUG_REP}: +{len(rows) * AUG_REP} rows', flush=True)
    return X, Y, Xa_, Ya_

def prepare_training():
    parts = [build_xy(load_F(tk), tk) for tk in TASKS] if MT else [build_xy(F, task)]
    X = np.concatenate([p[0] for p in parts]); Y = np.concatenate([p[1] for p in parts])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    # R3M: post-ReLU avgpool feats are ~36% exact zeros over 10 demos -> tiny sd -> held-out frames standardize to |z|~270.
    # Floor sd at a fraction of the median sd and clip z (only on when SD_FLOOR>0; default on for r3m, off otherwise).
    if SD_FLOOR > 0: sd = np.maximum(sd, SD_FLOOR * np.median(sd))
    if MT: sd[-len(TASKS):] = 1.0; mu[-len(TASKS):] = 0.0  # keep the task one-hot as is
    X = np.concatenate([X] + [x for p in parts for x in p[2]]); Y = np.concatenate([Y] + [y for p in parts for y in p[3]])
    return X, Y, mu, sd

SD_FLOOR = float(os.environ.get('SD_FLOOR', '0.1' if en.startswith('r3m') else '0'))
ZCLIP = 10.0 if SD_FLOOR > 0 else float('inf')
dev = 'cuda'
NEED_TRAIN, CKPT = True, None
if MT:
    CK_DIR = os.environ.get('MT_CKPT', os.path.join(os.path.dirname(OUT), '_mt_ckpt')); os.makedirs(CK_DIR, exist_ok=True)
    CKPT = f"{CK_DIR}/{en}_d{ndemo}_s{seed}{'_rr' if RR else ''}{'' if PROPRIO else '_np'}{f'_aug-{AUG}{AUG_REP}' if AUG else ''}{'_pm' if PM else ''}{f'_r{RES}' if RES != 128 else ''}.pt"
    if not os.path.exists(CKPT):
        try: os.close(os.open(CKPT + '.lock', os.O_CREAT | os.O_EXCL)); print('training multitask policy ->', CKPT, flush=True)
        except FileExistsError:
            t_w = time.time()
            while not os.path.exists(CKPT):
                assert time.time() - t_w < 5400, 'timed out waiting for the multitask checkpoint'
                time.sleep(10)
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=dev, weights_only=False); mu, sd = ck['mu'], ck['sd']; NEED_TRAIN = False
if NEED_TRAIN:
    X, Y, mu, sd = prepare_training()
    Xt, Yt = torch.tensor(np.clip((X - mu) / sd, -ZCLIP, ZCLIP), device=dev), torch.tensor(Y, device=dev)
    print(f'train rows {len(X)}, dim {X.shape[1]}', flush=True)
D = len(mu)

# ---- eval-time intervention on the representation (projection) ----
S_gt = np.load(f"{STATE}/{task}.npz") if os.path.exists(f"{STATE}/{task}.npz") else None; tgt = TARGET[task]  # GT states only for probes/projections
OBJ_SETS = {'target': [tgt] if tgt else [], 'other': [o for o in OBJS if o != tgt], 'irrel': irrelevant(task)}
# PERTURB can combine a representation intervention and an object perturbation with '+', e.g. tinlpP_irrel+irrel_large.
#   t prefix    : also apply the projection to the BC training inputs (train-time removal), not only at eval
#   inlpP/randP : INLP fit on the perturbed re-renders (pert/, irrelevant objects displaced) - in the demos the irrelevant
#                 objects barely move, so their positions are not decodable there (R^2<=0) and plain inlp_irrel removes
#                 nothing meaningful. randP = as many random directions as inlpP removed (matched control).
_parts = PERTURB.split('+')
PSPEC = next((q for q in _parts if re.match(r't?(proj|inlp|rand)', q)), 'none')
OSPEC = next((q for q in _parts if q.endswith(('_jitter', '_large'))), 'none')
_m = re.match(r'(t?)(proj|inlpP|randP|inlp|rand)(\d*)_(\w+)$', PSPEC)
TRAIN_PROJ = bool(_m and _m.group(1))
mode = _m.group(2) if _m else 'none'
if _m and _m.group(3): INLP_ROUNDS = int(_m.group(3))  # e.g. inlp10_target / rand10_target = 10 rounds (~3 dirs each)
if mode in ('proj', 'inlp', 'rand', 'inlpP', 'randP'):
    # proj_*: remove the 3 ridge-probe directions once. inlp_*: iterate (fit probe, remove its directions) until the
    # attribute is no longer linearly decodable from held-out demos (amnesic probing / INLP), max INLP_ROUNDS.
    # rand_*: control, remove 3*INLP_ROUNDS random directions per block.
    kind = _m.group(4)
    attr = S_gt['eef_pos'] if kind == 'eef' else np.concatenate([S_gt[f'{o}_pos'] for o in OBJ_SETS[kind]], 1) if OBJ_SETS[kind] else None
    assert attr is not None, f'no {kind} object for this task'
    tr = S_gt['demo'] < 40; te = ~tr
    if ORACLE:  # zero-out (set to train mean) the input dims that carry this attribute
        npos = 3 * len(OBJ_IN)
        oi = [OBJ_IN.index(o) for o in OBJ_SETS.get(kind, []) if o in OBJ_IN]
        dims = [3 * i + k for i in oi for k in range(3)] if kind != 'eef' else list(range(npos, npos + 3))
        assert dims, f'oracle input has no {kind} dims'
        mask = torch.ones(D, device=dev); mask[dims] = 0
        def intervene(xs): return xs * mask  # xs is standardized -> 0 == train mean
    else:
        C2 = 2 * F['agent_cls'].shape[1]
        Xs = np.clip((np.c_[F['agent_cls'], F['eih_cls']] - mu[:C2]) / sd[:C2], -ZCLIP, ZCLIP); Ps = []
        rounds = INLP_ROUNDS if mode in ('inlp', 'inlpP') else 1
        if mode in ('inlp', 'inlpP') and _m.group(3): EARLY_STOP = False  # dose-response: force exactly N rounds
        else: EARLY_STOP = True
        Yc = attr - attr[tr].mean(0); prng = np.random.default_rng(seed + 999)
        C = F['agent_cls'].shape[1]; BLOCKS = [(0, C), (C, 2 * C)]  # per camera block (768 for ViT-B, 2048 for R3M)
        LAM = 1.0  # fixed ridge lambda for the original modes; inlpP/randP pick it per block by grouped CV (below)
        def probe_r2(Xp, a=None, b=None):
            a = tr if a is None else a; b = te if b is None else b
            W = np.linalg.solve(Xp[a].T @ Xp[a] + LAM * np.eye(Xp.shape[1]), Xp[a].T @ Yc[a])
            return W, 1 - ((Xp[b] @ W - Yc[b]) ** 2).sum() / (Yc[b] ** 2).sum()
        if mode in ('inlpP', 'randP'):
            PD = np.load(f"{ROOT}/pert/{task}.npz"); PF = np.load(f"{ROOT}/pert/feat_{en}_{task}.npz")
            Xp_ = np.c_[PF['agent_cls'], PF['agent_pm'], PF['eih_cls'], PF['eih_pm']] if PM else np.c_[PF['agent_cls'], PF['eih_cls']]
            assert Xp_.shape[1] == 2 * C, 'pert features do not match the policy input'
            Xs = np.clip((Xp_ - mu[:2 * C]) / sd[:2 * C], -ZCLIP, ZCLIP)
            attr = np.concatenate([PD[f'{o}_pos'] for o in OBJ_SETS[kind]], 1)
            tr = PD['demo'] < 40; te = ~tr; Yc = attr - attr[tr].mean(0)
        for lo, hi in BLOCKS:
            n = hi - lo; P = np.eye(n); Xb = Xs[:, lo:hi]
            if mode in ('inlpP', 'randP'):  # ~600 frames vs 768-2048 dims: lambda=1 overfits (held-out R^2 < 0), so CV it
                dg = PD['demo']; cvs = []
                for lam in (1, 10, 100, 1e3, 1e4, 1e5):
                    LAM = lam; cvs.append(np.mean([probe_r2(Xb, tr & (dg % 5 != k), tr & (dg % 5 == k))[1] for k in range(5)]))
                LAM = (1, 10, 100, 1e3, 1e4, 1e5)[int(np.argmax(cvs))]
            _, r2_0 = probe_r2(Xb)
            if mode == 'rand':
                Q, _ = np.linalg.qr(prng.standard_normal((n, 3 * INLP_ROUNDS))); P = np.eye(n) - Q @ Q.T
            else:
                for it in range(rounds):
                    W, r2 = probe_r2(Xb @ P)
                    if EARLY_STOP and (it > 0 or mode == 'inlpP') and r2 < 0.05: break  # inlpP: block w/o the info -> remove nothing
                    Q, _ = np.linalg.qr(W); P = P @ (np.eye(n) - Q @ Q.T)
            if mode == 'randP':  # matched control: same number of random directions as INLP removed
                k = int(round(n - np.trace(P))); Q, _ = np.linalg.qr(prng.standard_normal((n, k))); P = np.eye(n) - Q @ Q.T
            _, r2_end = probe_r2(Xb @ P)
            proj_info.append(dict(block=lo, removed_dirs=int(round(n - np.trace(P))), r2_before=float(r2_0), r2_after=float(r2_end), lam=float(LAM)))
            Ps.append(torch.tensor(P, device=dev, dtype=torch.float32))
        print('projection:', proj_info, flush=True)
        def intervene(xs):
            xs = xs.clone()
            for (lo, hi), P in zip(BLOCKS, Ps):
                xs[..., lo:hi] = xs[..., lo:hi] @ P.T  # works for one frame [D] and for a training batch [B, D]
            return xs
else:
    def intervene(xs): return xs

# ---- train (after the intervention is built, so train-time removal can use it) ----
assert not (MT and TRAIN_PROJ), 'train-time projection is single-task only'
net = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 7 * CH)).to(dev)
if NEED_TRAIN:
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    t0 = time.time()
    for it in range(STEPS):
        b = torch.randint(0, len(Xt), (BS,), device=dev)
        xb = Xt[b] + NOISE * torch.randn_like(Xt[b])  # feature noise aug
        if TRAIN_PROJ: xb = intervene(xb)  # train-time removal: the policy never sees the projected-out directions
        loss = (net(xb) - Yt[b]).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 1000 == 0 or it == STEPS - 1: print(f'it {it} loss {loss.item():.4f} {time.time() - t0:.0f}s', flush=True)
    final_loss = loss.item()
    if MT:
        torch.save(dict(net=net.state_dict(), mu=mu, sd=sd, final_loss=final_loss), CKPT + '.tmp'); os.replace(CKPT + '.tmp', CKPT)
        if os.path.exists(CKPT + '.lock'): os.remove(CKPT + '.lock')
else:
    net.load_state_dict(ck['net']); final_loss = ck['final_loss']; print('loaded', CKPT, flush=True)
net.eval()

rng = np.random.default_rng(seed * 7 + 123)
def perturb_objects(env):
    """Jitter object xy positions at episode start (sim-state perturbation)."""
    if OSPEC != 'none':
        which, amount = OSPEC.split('_')
        objs = OBJ_SETS[which]; sig = {'jitter': 0.02 if which == 'target' else 0.03, 'large': 0.06}[amount]
        assert objs, f'no {which} object for this task'
        for o in objs:
            q = env.sim.data.get_joint_qpos(f'{o}_joint0').copy(); q[:2] += rng.normal(0, sig, 2)
            env.sim.data.set_joint_qpos(f'{o}_joint0', q)
        env.sim.forward()

# ---- eval ----
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
b = benchmark.get_benchmark_dict()[SUITE]()
# LP_CATEGORY: evaluate on the LIBERO-plus robustness variants of this task in that category (e.g. "Objects Layout"),
# one episode per variant with its own bddl + init state (the benchmark protocol), instead of 20 standard episodes.
LP_CATEGORY = os.environ.get('LP_CATEGORY', '')
if LP_CATEGORY:
    import libero.libero.benchmark as _bm
    _tc = json.load(open(os.path.join(os.path.dirname(_bm.__file__), 'task_classification.json')))[SUITE]
    _meta = {x['name']: x for x in _tc if x['category'] == LP_CATEGORY and x['name'].startswith(task + '_')}
    names = b.get_task_names(); variants = [i for i, nm in enumerate(names) if nm in _meta]
    assert variants, f'no LIBERO-plus {LP_CATEGORY} variants for {task}'
    neval = len(variants); lp_log = []
else:
    ti = TASKS.index(task); t = b.get_task(ti)
    bddl = os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file)
    init_states = b.get_task_init_states(ti)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
enc = None if ORACLE else Encoder(en)
mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)
succ = []
SAVE_VIDEO = int(os.environ.get('SAVE_VIDEO', '0'))  # save agentview frames of the first N episodes (demo videos)
for ep in range(neval):
    if LP_CATEGORY:
        vi = variants[ep]; tv = b.get_task(vi)
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'), tv.problem_folder, tv.bddl_file),
                                 camera_heights=RES, camera_widths=RES)
        init_states = b.get_task_init_states(vi)
    env.reset(); env.seed(seed * 1000 + ep)
    obs = env.set_init_state(init_states[0 if LP_CATEGORY else ep % len(init_states)]); perturb_objects(env)
    for _ in range(5): obs, _, _, _ = env.step(np.zeros(7))  # settle, as in LIBERO eval
    done, steps = False, 0
    frames = [] if ep < SAVE_VIDEO else None
    while not done and steps < MAXT:
        with torch.no_grad():
            if ORACLE:
                x = torch.tensor(obs_vec(obs), device=dev, dtype=torch.float32)
            else:
                ac, ap = enc(upright(obs['agentview_image'])[None]); ec, ep_ = enc(upright(obs['robot0_eye_in_hand_image'])[None])
                if PM: ac, ec = torch.cat([ac, ap], 1), torch.cat([ec, ep_], 1)
                extra = np.r_[obs['robot0_joint_pos'], obs['robot0_gripper_qpos']] if PROPRIO else np.zeros(0)
                if MT: extra = np.r_[extra, np.eye(len(TASKS))[TASKS.index(task)]]
                x = torch.cat([ac[0], ec[0], torch.tensor(extra, device=dev, dtype=torch.float32)])
            acts = net(intervene(((x - mu_t) / sd_t).clamp(-ZCLIP, ZCLIP))[None])[0].view(CH, 7).cpu().numpy()
        for a in acts[:EXEC]:
            obs, r, done, info = env.step(np.clip(a, -1, 1)); steps += 1
            if frames is not None: frames.append(np.ascontiguousarray(upright(obs['agentview_image'])))
            if done or steps >= MAXT: break
    succ.append(bool(done)); print(f'ep {ep} success={done} steps={steps}', flush=True)
    if LP_CATEGORY:
        m = _meta[names[vi]]; lp_log.append(dict(name=names[vi], level=m['difficulty_level'], success=bool(done))); env.close()
    if frames is not None: np.savez_compressed(f'{OUT}/video_ep{ep}.npz', frames=np.stack(frames).astype(np.uint8), success=bool(done))
if not LP_CATEGORY: env.close()
sr = float(np.mean(succ))
res = dict(suite=SUITE, encoder=en, task=task, n_demos=ndemo, seed=seed, perturb=PERTURB, tag=TAG, proj_info=proj_info, n_eval=neval, success_rate=sr, final_loss=final_loss, mt=MT, rr=RR, proprio=PROPRIO, pm=PM, res=RES)
if LP_CATEGORY: res.update(lp_category=LP_CATEGORY, lp=lp_log)
json.dump(res, open(f"{OUT}/result.json", 'w')); print('RESULT', json.dumps(res))
