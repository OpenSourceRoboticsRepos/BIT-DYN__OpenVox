# CLAUDE.md

## What this is

OpenVox (IROS 2025, arXiv 2502.16528): incremental instance-level open-vocabulary voxel mapping from
posed RGB-D images. Python with a small CUDA kernel; no ROS, no training.

## Architecture

- `main.py`: reads a sequence into memory (`rgbd_stream`, images resized to 600x340 for Replica), calls
  `OpenVox.integrate` per frame and `finalize` at the end. Data paths are absolute paths of the authors.
- `openvox.py`: class `OpenVox`. `integrate` fuses depth into a dense TSDF volume (every frame); on every
  `instance_skip`-th frame it runs YOLO-World (boxes), TAP (masks and captions) and SBERT (caption
  features), and `merge_instance` associates the masks with the instance voxels (0.8 geometry +
  0.2 feature similarity, threshold `pro_thre`) and updates the per-voxel counts (3 ids + "other").
  `finalize` writes `tsdf_mesh.ply`, `instance.ply`, `instance_ids.npy` (x y z id r g b),
  `instance_feature.pt` and `offline_vis/`.
- `thirdparty/tsdf-cuda`: torch CUDA extension for the TSDF update.
- `config/*.yaml`, `calib/*.txt`; `data/yolo_labels.txt` is the detector vocabulary.
- `vis/vis_interaction.py`: Open3D viewer with text queries.

## Docker

- `Dockerfile`: CUDA 11.8, Python 3.10, torch 2.1.2; symbolic links for the absolute paths.
- `docker/README.md`: download, build and run commands.
- `docker/fetch_replica.py`, `docker/fetch_weights.py`, `docker/prepare_clip.py`: data and weights.
- `docker/run_demo.sh`: Xvfb, `main.py --vis_gui`, then `docker/evaluate.py` (stand-in evaluation).
- `--vis_gui` is needed: without it `save_eval` fails, `images_vis` is only created by `set_gui`.
