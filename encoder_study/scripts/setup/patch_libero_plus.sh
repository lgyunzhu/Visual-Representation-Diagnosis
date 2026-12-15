set -e
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo; cd /tmp/lp_liuyiduo/LIBERO-plus
A=libero/libero/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets
[ -d $A ] && mv $A libero/libero/assets && rm -rf libero/libero/inspire
ls libero/libero/assets
# wand (ImageMagick) is only used by the sensor-noise perturbation; a stub keeps env_wrapper importable without ImageMagick
mkdir -p wand
cat > wand/__init__.py <<'P'
P
cat > wand/api.py <<'P'
class _F: pass
class _L:
    def __getattr__(self, k): f = _F(); setattr(self, k, f); return f
library = _L()
P
cat > wand/image.py <<'P'
class Image:
    def __init__(self, *a, **k): raise RuntimeError('wand stub: sensor-noise perturbation unavailable')
P
cd /tmp/lp_liuyiduo && tar cf $S/libero_plus_code.tar LIBERO-plus && ls -la $S/libero_plus_code.tar && echo FIX_DONE
