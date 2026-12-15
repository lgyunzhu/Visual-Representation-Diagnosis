#!/bin/bash
source "${REPO:?run: source phase0/env.sh first}"/exp1/env.sh
python scripts/render_cf.py --cond orig --demos 0-49
python scripts/render_cf.py --cond rr --copies 1
for c in aug10 wrong10 app augcb10 aug6 aug2; do python scripts/render_cf.py --cond $c --copies 2; done
python scripts/render_cf.py --cond probe10 --demos 30-49 --copies 2
