import sys, os; sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import multiprocessing as mp, json, glob
sys.path.insert(0, os.path.expandvars("$REPO/exp1/scripts"))
import retarget as RT
import render_cf as RC
RC.FEAT = os.path.expandvars("$SCRATCH/phase0/exp1/data/feat_test")   # don't pollute real outputs
RT.out_path = RC.out_path
R = float(sys.argv[1])
class Q:
    def put(self, x):
        if x is not None: print("OK", x[0].split('/')[-1], x[1].shape, flush=True)
if __name__ == "__main__":
    tasks = [1,2,3,4,5,6,8,9]; demos = [0,1]
    jobs = [(t, d, 0) for t in tasks for d in demos]
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=RT.worker, args=(jobs[i::4], f"rt{int(R)}", R/100, 0, i, Q())) for i in range(4)]
    for p in ps: p.start()
    for p in ps: p.join()
    fails = glob.glob(RC.FEAT + f"/dinov2/rt{int(R)}/*.fail")
    print("fails", len(fails), "of", len(jobs))
    for f in fails: print(f.split('/')[-1], open(f).read()[:200])
