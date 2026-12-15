S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo; mkdir -p $S/data/libero_goal; cd $S/data/libero_goal
for t in open_the_middle_drawer_of_the_cabinet open_the_top_drawer_and_put_the_bowl_inside push_the_plate_to_the_front_of_the_stove put_the_bowl_on_the_plate put_the_bowl_on_the_stove put_the_bowl_on_top_of_the_cabinet put_the_cream_cheese_in_the_bowl put_the_wine_bottle_on_the_rack put_the_wine_bottle_on_top_of_the_cabinet turn_on_the_stove; do
  f=${t}_demo.hdf5; [ -s $f ] && [ $(stat -c %s $f) -gt 100000000 ] && continue
  curl -sL -o $f "https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/libero_goal/$f"; ls -la $f
done; echo DL_DONE
