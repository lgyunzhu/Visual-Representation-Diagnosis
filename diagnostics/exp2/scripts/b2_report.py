"""Summarise reports/b2_decoders.json into reports/b2_decoders.md (mean over the 7 move tasks)."""
import json, numpy as np
d = json.load(open("reports/b2_decoders.json"))
L = ["## B2 decoder precheck (DINOv2 features -> object position, test demos 45-49 frames, randomized layouts)", "",
     f"Frames: train {d['n']['train']}, select {d['n']['select']}, test {d['n']['test']}. Errors in cm, mean over the 7 move tasks.",
     "rmse/axis = RMSE per axis (comparable to the per-axis sigma of the noise runs).", "",
     "| features | camera | head | picked rmse/axis | picked median xy | picked p90 xy | goal rmse/axis | goal median xy | R2 rel |",
     "|---|---|---|---|---|---|---|---|---|"]
for k, v in d.items():
    if "|" not in k: continue
    f, c, h = k.split("|"); ts = [t for t in v if t.isdigit()]
    m = lambda role, key: np.mean([v[t][role][key] for t in ts])
    L.append(f"| {f} | {c} | {h} | {m('picked','rmse_axis_cm'):.2f} | {m('picked','median_xy_cm'):.2f} | {m('picked','p90_xy_cm'):.2f} | "
             f"{m('goal','rmse_axis_cm'):.2f} | {m('goal','median_xy_cm'):.2f} | {v['r2_rel_mean']:.3f} |")
b = d["grid|both|linear"]
L += ["", "### Best decoder (grid|both|linear) per task", "", "| task | picked | rmse x/y/z | median xy | p90 xy | goal | rmse x/y/z |", "|---|---|---|---|---|---|---|"]
for t, v in ((t, b[t]) for t in b if t.isdigit()):
    p, g = v["picked"], v["goal"]
    L.append(f"| #{int(t)+1} | {p['obj']} | {'/'.join(f'{x:.2f}' for x in p['rmse_xyz_cm'])} | {p['median_xy_cm']:.2f} | {p['p90_xy_cm']:.2f} | "
             f"{g['obj']} | {'/'.join(f'{x:.2f}' for x in g['rmse_xyz_cm'])} |")
tb = d["temporal_best"]
L += ["", f"### Temporal structure of the error along real demos 45-49 (Phase 0 demo features, decoder {tb['decoder']}, picked object)", "",
      "| task | per-episode bias std/axis | within-episode std/axis | lag-1 autocorr (per step) |", "|---|---|---|---|"]
for t, v in tb["per_task"].items():
    L.append(f"| #{int(t)+1} | {v['bias_std_axis_cm']:.2f} | {v['within_std_axis_cm']:.2f} | {v['lag1_autocorr']:.2f} |")
open("reports/b2_decoders.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
