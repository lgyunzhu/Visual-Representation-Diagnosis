# Login node, one time: pack the conda env into one tar (fast to copy to node-local /tmp) and pre-download encoder weights.
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
source $S/eecs442/activate_env.sh
du -sh $S/envs/eecs442
tar cf $S/envpack.tar -C $S/envs eecs442 && ls -la $S/envpack.tar
python - <<'PY' 2>&1 | grep -v -i warn | tail -5
from huggingface_hub import snapshot_download
for r in ['facebook/dinov2-base', 'openai/clip-vit-base-patch16', 'google/siglip-base-patch16-224',
          'theaiinstitute/theia-base-patch16-224-cddsv', 'facebook/deit-base-patch16-224']:
    snapshot_download(r, allow_patterns=['*.json', '*.safetensors', '*.py', '*.txt', '*.model'])
    print('ok', r)
PY
du -sh $S/cache/hf
echo PREP_DONE
