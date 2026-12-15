set -e
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo; T=/tmp/lps_$USER
module load python3.10-anaconda >/dev/null 2>&1; export PATH=$T/venv/bin:$PATH
python -c "import numpy, scipy, PIL; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
D=/tmp/lp_liuyiduo/LIBERO-plus/_deps; rm -rf $D
python -m pip install -q --target $D --no-deps "scikit-image==0.24.0" lazy_loader "imageio==2.34.2" "tifffile==2024.8.30" "networkx==3.3" 2>&1 | tail -2
PYTHONPATH=$D python -c "from skimage.filters import gaussian; print('skimage ok')"
cd /tmp/lp_liuyiduo && tar cf $S/libero_plus_code.tar LIBERO-plus && echo DEPS_DONE
