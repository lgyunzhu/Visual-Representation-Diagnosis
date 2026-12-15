# job lines "<TAG> <PERTURB> <enc> <task> <neval> <seed>" for the strong-setting erasure experiments (same as pod mkjobs ctl/irr)
import sys
T = "open_the_middle_drawer_of_the_cabinet open_the_top_drawer_and_put_the_bowl_inside push_the_plate_to_the_front_of_the_stove put_the_bowl_on_the_plate put_the_bowl_on_the_stove put_the_bowl_on_top_of_the_cabinet put_the_cream_cheese_in_the_bowl put_the_wine_bottle_on_top_of_the_cabinet put_the_wine_bottle_on_the_rack turn_on_the_stove".split()
NOTGT = {'turn_on_the_stove', 'open_the_middle_drawer_of_the_cabinet', 'open_the_top_drawer_and_put_the_bowl_inside'}
CTL = ['proj_target', 'inlp_target', 'rand_target', 'proj_eef', 'inlp_eef', 'rand_eef']
IRR = ['inlpP_irrel', 'randP_irrel', 'inlpP_irrel+irrel_large', 'randP_irrel+irrel_large', 'tinlpP_irrel+irrel_large', 'trandP_irrel+irrel_large']
seeds = [int(s) for s in sys.argv[1].split(',')]
L = []
for s in seeds:
    for p in IRR + CTL:          # irrelevant-info conditions first (Exp 7), then needed-info controls (Exp 8)
        for en in ['dinov2_b', 'clip_b16', 'r3m_50']:
            for t in T:
                if p.endswith('target') and t in NOTGT: continue
                L.append(f"_s224{p} {p} {en} {t} 10 {s}")
print('\n'.join(L))
