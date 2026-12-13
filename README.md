# Campus parking detection with YOLO11

[中文指南](README.zh-CN.md) · [Dataset configuration](data.example.yaml)

This repository contains research scripts for locating vehicles in front and overhead views of suspected parking violations on campus roads. The detector predicts one bounding-box class, `illegal_parked_vehicle` (ID 0). A box locates a vehicle. It cannot establish whether parking was unlawful. The dataset lacks systematic legal-parking controls.

**What is included** — training, held-out evaluation, figure generation and dataset packaging code. Images, labels, trained weights and run outputs are not bundled. No public dataset download is provided here.

## Run a baseline

Run from the repository root. Create an isolated environment with `python -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS.

```sh
python -m pip install -r requirements.txt
python code/train_yolo11.py --help
python code/evaluate_yolo11.py --help
```

Both help commands also work before installing the packages. For a real run, supply an authorized YOLO detection dataset. Use matching filenames and one row per box, in normalized `class x_center y_center width height` format. For example, `0 0.50 0.50 0.20 0.10` marks a centered vehicle spanning 20% of the image width and 10% of its height.

```text
data.example.yaml
data/
  images/{train,val,test}/
  labels/{train,val,test}/
```

Pair `data/images/train/a.jpg` with `data/labels/train/a.txt`. Keep related frames from the same capture in one split to reduce leakage. Use the sample YAML with this layout, or pass your own YAML via `--data`. Without that flag the scripts look for `data.yaml` at the repository root.

```sh
python code/train_yolo11.py --data data.example.yaml --name baseline --epochs 15 --imgsz 416 --batch 4 --device cpu
python code/evaluate_yolo11.py --data data.example.yaml --weights runs/baseline/weights/best.pt --device cpu
```

The first run may download `yolo11n.pt`. For offline use, pass a local checkpoint with `--model`. Training sets seed 42, patience 8 and zero loader workers. Both commands accept `--project` to change the output directory. Repeated runs may receive a numbered suffix. Use the actual checkpoint path shown by training. Tune on validation data, then evaluate the chosen model on the test split. Evaluation prints metrics and writes artifacts under `runs/test_eval` by default.

## Research utilities

- `python code/make_final_paper_assets.py` writes tables and figures to `parking_violation_yolo11_project/paper_assets/`. The script contains fixed study values and looks for existing prediction images in `outputs/final_test_predictions/` under that project. These figures do not report a new training run.
- `python code/build_scientific_data_release.py` expects the same images/labels structure under `车辆违停YOLO11_完整标注数据集/` at the repository root. It creates `Campus_Illegal_Parking_Dual_View_Dataset_ScientificData_Package/` with a YAML file, YOLO labels, COCO annotations, metadata and a manuscript draft. Move an existing package before rebuilding. The package keeps archival labels in `data/labels_yolo/` and a matching copy in `data/labels/` for training. Rebuild from source after edits.
- Review missing or malformed labels, manuscript numbers, faces, plates, location details and permissions before sharing. Removing EXIF does not anonymize image pixels. The dataset license mentioned in the generator is a proposal only.

## Reporting a problem

Include the command, Python and Ultralytics versions, device, split and traceback. Use a synthetic example instead of identifiable street images.

Run the CLI tests without training dependencies using `python -m unittest discover -s tests`.

## License

Original project code is licensed under [GNU AGPL v3.0 only](LICENSE) (SPDX: AGPL-3.0-only). This grant does not cover datasets, images, model weights or third-party materials. Dependencies retain their own licenses.
