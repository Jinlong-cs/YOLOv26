# Dataset Discovery Report

<!-- ADE20K Discovery:START -->
## ADE20K Discovery
- Raw root: `/workspace/YOLOv26/data/datasets_raw/ADE20K`
- Train images: 20210
- Val images: 2000
- Train annotations: 20210
- Val annotations: 2000
- Annotation format: `index_png` (single-channel index PNG (dtype=uint8, unique_count=17, max=150))
- Class-name file exists: `True` (/workspace/YOLOv26/data/datasets_raw/ADE20K/objectInfo150.txt)
- Class rows parsed: 150
- Size stats (train): {'sampled': 500, 'min_w': 200, 'max_w': 1538, 'min_h': 200, 'max_h': 1538, 'typical': [{'w': 683, 'h': 512, 'count': 152}, {'w': 512, 'h': 683, 'count': 56}, {'w': 768, 'h': 512, 'count': 51}, {'w': 770, 'h': 512, 'count': 16}, {'w': 256, 'h': 256, 'count': 16}]}
- Size stats (val): {'sampled': 500, 'min_w': 200, 'max_w': 1243, 'min_h': 180, 'max_h': 975, 'typical': [{'w': 683, 'h': 512, 'count': 108}, {'w': 256, 'h': 256, 'count': 74}, {'w': 768, 'h': 512, 'count': 25}, {'w': 512, 'h': 683, 'count': 19}, {'w': 640, 'h': 480, 'count': 13}]}
- Example train image paths:
  - `/workspace/YOLOv26/data/datasets_raw/ADE20K/images/training/ADE_train_00001327.jpg`
  - `/workspace/YOLOv26/data/datasets_raw/ADE20K/images/training/ADE_train_00008485.jpg`
  - `/workspace/YOLOv26/data/datasets_raw/ADE20K/images/training/ADE_train_00012624.jpg`
  - `/workspace/YOLOv26/data/datasets_raw/ADE20K/images/training/ADE_train_00013782.jpg`
  - `/workspace/YOLOv26/data/datasets_raw/ADE20K/images/training/ADE_train_00016754.jpg`
<!-- ADE20K Discovery:END -->
<!-- KITTI Semantic Discovery:START -->
## KITTI Semantic Discovery
- Raw root: `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic`
- Train images: 200
- Test images: 200
- Train semantic labels: 200
- Train semantic_rgb labels: 200
- Train instance labels: 200
- Semantic label format: `index_png` (single-channel class-id PNG (dtype=uint8, unique_count=14, max=28))
- Label definition file exists: `True` (/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/devkit_semantics/devkit/helpers/labels.py)
- Parsed label rows from labels.py: 35
- Size stats (train images): {'sampled': 200, 'min_w': 1224, 'max_w': 1242, 'min_h': 370, 'max_h': 376, 'typical': [{'w': 1242, 'h': 375, 'count': 155}, {'w': 1241, 'h': 376, 'count': 30}, {'w': 1238, 'h': 374, 'count': 13}, {'w': 1224, 'h': 370, 'count': 2}]}
- Example train image paths:
  - `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/data_semantics/training/image_2/000010_10.png`
  - `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/data_semantics/training/image_2/000066_10.png`
  - `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/data_semantics/training/image_2/000098_10.png`
  - `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/data_semantics/training/image_2/000107_10.png`
  - `/workspace/YOLOv26/data/datasets_raw/KITTI Semantic/data_semantics/training/image_2/000194_10.png`
<!-- KITTI Semantic Discovery:END -->
