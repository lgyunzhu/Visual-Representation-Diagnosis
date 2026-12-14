source "$(dirname "${BASH_SOURCE[0]}")/../phase0/env.sh"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONWARNINGS=ignore
cd $REPO/exp1
