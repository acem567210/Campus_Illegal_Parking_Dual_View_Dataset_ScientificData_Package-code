# 校园道路双视角车辆检测

[English](README.md) · [数据配置示例](data.example.yaml)

这个项目用 YOLO11 在正视和俯视的疑似违停场景中定位车辆。模型只预测一个类别 `illegal_parked_vehicle`，编号为 0。由于缺少系统采集的合法停车对照样本，检测框只能说明车辆位置，无法单独判断是否违停。

仓库提供训练、测试、论文制图和数据打包脚本。原始图片、标注、模型权重和实验输出需另行准备。仓库目前没有公开数据下载地址。

## 从零运行

在仓库根目录打开 PowerShell，执行以下命令。Linux 和 macOS 用户请将第二行换成 `source .venv/bin/activate`。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python code/train_yolo11.py --help
python code/evaluate_yolo11.py --help
```

两条帮助命令无需安装训练依赖。实际训练前，请准备有权使用的 YOLO 格式数据。将图片放进 `data/images/`，同名标注放进 `data/labels/`。两个目录下都要有训练集 train、验证集 val 和测试集 test。来自同一段拍摄的相近画面应放在同一组，避免数据泄漏。

例如，`data/images/train/a.jpg` 对应 `data/labels/train/a.txt`。每行依次写类别编号、中心横坐标、中心纵坐标、宽、高，坐标和尺寸均为归一化数值。示例 `0 0.50 0.50 0.20 0.10` 表示框位于画面中央，宽占图像的 20%，高占 10%。

```powershell
python code/train_yolo11.py --data data.example.yaml --name baseline --epochs 15 --imgsz 416 --batch 4 --device cpu
python code/evaluate_yolo11.py --data data.example.yaml --weights runs/baseline/weights/best.pt --device cpu
```

- 首次训练可能下载 `yolo11n.pt`。离线时用 `--model` 指向本地权重。随机种子为 42，早停耐心值为 8，数据加载进程数为 0。
- 自定义数据用 `--data` 指向对应的 YAML 文件。省略该参数时默认使用仓库根目录的 `data.yaml`。用 `--project` 修改输出目录。
- 若重复运行，训练目录可能自动加上数字。请根据实际目录修改 `--weights`。先用验证集调参，再用测试集评估选定的模型。指标会打印到终端，默认评估目录为 `runs/test_eval`。

## 论文制图和数据打包

1. 执行 `python code/make_final_paper_assets.py`，在 `parking_violation_yolo11_project/paper_assets/` 生成图表。脚本使用写在源码中的研究数据，预测示例从该项目的 `outputs/final_test_predictions/` 读取。新实验的指标应以实际评估输出为准。
2. 在仓库根目录的 `车辆违停YOLO11_完整标注数据集/` 下按上面的 images 和 labels 结构准备数据，执行 `python code/build_scientific_data_release.py`。输出目录为 `Campus_Illegal_Parking_Dual_View_Dataset_ScientificData_Package/`。如已存在，请先将旧包移到其他位置。
3. 数据包包含 YAML 配置、YOLO 标注、COCO 标注、元数据和论文草稿。`data/labels_yolo/` 保留归档标注，`data/labels/` 供训练读取。修正标注后请从源数据重新打包。

公开分享前，请核查缺失或异常标注、论文数值、车牌、人脸、位置和授权范围。移除 EXIF 无法遮挡画面中的个人信息。打包脚本中的数据许可只是建议。

报告问题时请附运行命令、Python 和 Ultralytics 版本、设备、数据划分和报错信息。请使用合成示例展示问题。

运行 `python -m unittest discover -s tests` 可在不安装训练依赖的情况下检查命令行参数传递。

## 许可

本项目原创代码采用 [GNU AGPL v3.0](LICENSE)（AGPL-3.0-only）。许可范围不含数据集、图片、模型权重及第三方材料。依赖项保留各自的许可。
