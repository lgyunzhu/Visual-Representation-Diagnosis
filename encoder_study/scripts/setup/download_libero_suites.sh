S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
for su in libero_spatial libero_object libero_10; do
  mkdir -p $S/data/$su; cd $S/data/$su
  curl -s "https://huggingface.co/api/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/$su" | python3 -c "import json,sys; [print(x['path'].split('/')[-1]) for x in json.load(sys.stdin)]" > files.txt
  while read f; do [ -s "$f" ] || curl -sL -o "$f" "https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/$su/$f"; done < files.txt
  echo "$su: $(ls *.hdf5 | wc -l) files, $(du -sh . | cut -f1)"
done; echo DL_DONE
