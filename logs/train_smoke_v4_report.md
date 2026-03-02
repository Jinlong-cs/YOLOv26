# Smoke Training Report (unified_4class_v4)

- dataset_yaml: `data/datasets_ultra/unified_4class_v4/dataset.yaml`
- model: `yolo26n-seg.pt`
- command: `yolo task=segment mode=train model=yolo26n-seg.pt data=data/datasets_ultra/unified_4class_v4/dataset.yaml imgsz=640 epochs=1 batch=8 device=0 project=wheelchair_stairs_seg name=smoke_unified4class_v4`
- train_images: `812`
- val_images: `90`
- val_stairs_images_self: `50`
- run_dir: `runs/segment/wheelchair_stairs_seg/smoke_unified4class_v4`
- train_log: `logs/train_smoke_v4.log`
- stairs_box_recall: `0.165`
- stairs_box_map50: `0.169`
- stairs_mask_recall: `0.165`
- stairs_mask_map50: `0.176`
