# CampusLitter · 校园垃圾检测

DDA4220 课程项目。我们用 YOLO11n 在照片中定位垃圾，比较零样本检测、任务微调、高分辨率推理和 SAHI 切片推理，重点分析烟头、瓶盖等小目标的漏检。

[中期报告（修订版）](docs/%5Brevised%5Dmidterm_report.pdf) · [开题书](docs/DDA4220_research_proposal.pdf) · [实验结果与复现命令](docs/README.md)

在 TACO 的 206 张测试图上，完整训练集微调模型的 mAP50 为 **0.349**。切片推理把小目标召回率从 16.8% 提升至 24.3%，每图误报数也从 0.84 增至 2.62。校园实景上的泛化效果仍待验证。

## 快速开始

在仓库根目录运行以下命令。建议使用 Python 3.12 和独立虚拟环境。使用 GPU 时，请先安装适配本机的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/make_figures.py
```

测试和绘图都可以离线运行，无需下载照片或模型。绘图脚本读取仓库中的标注和评估记录，在 `runs/figures/` 输出 PDF 和 PNG。

## 从零训练单类模型

以下命令用于新克隆的仓库。下载器会跳过已有图片。若本地已生成 `data/yolo_1cls_full/data.yaml`，可跳过前三步。转换工具会保留已有的非空目录，重新转换时请指定新的 `--out`。

```bash
python tools/download_parallel.py --size orig
python tools/make_thumbs.py
python tools/taco2yolo.py --source thumb640x --map map_1 --reuse-split configs/splits/full.json --out data/yolo_1cls_full
python tools/train.py --data data/yolo_1cls_full/data.yaml --name taco_full_y11n --epochs 100 --patience 25
python tools/eval_suite.py --models T2b --split test --out runs/eval/t2b.json
```

训练和评估默认使用第一个 GPU。仅使用 CPU 时，在相应命令末尾加 `--device cpu`。预训练权重放在 `weights/`，微调权重保存在 `runs/detect/<name>/weights/`。首次运行可能需要联网下载预训练权重。

## 仓库结构

| 目录 | 内容 | Git 管理范围 |
| --- | --- | --- |
| [tools/](tools/) | 下载、预处理、训练、评估和绘图 | Python 源码 |
| [configs/](configs/) | 类别映射、固定的数据划分 | 配置文件 |
| [data/](data/) | TACO 标注、原图、缩略图和 YOLO 数据集 | 仅官方标注 |
| [results/](results/) | 报告使用的指标、训练参数和曲线数据 | 实验快照 |
| [docs/](docs/) | 开题书、修订版中期报告、实验说明 | 当前文档 |
| [tests/](tests/) | 数据转换、数据划分和评估测试 | 测试源码 |
| `runs/`、`weights/` | 本地训练、评估、图表和模型文件 | 忽略 |

## 数据来源

标注和类别映射来自 [TACO 上游版本 70479ad](https://github.com/pedropro/TACO/tree/70479ad9adc3da971a8ae75ac97eb1026910eec7)，保留了 [上游许可](licenses/TACO.txt)。数据集论文为 Pedro F. Proença 和 Pedro Simões 的 [TACO: Trash Annotations in Context for Litter Detection](https://arxiv.org/abs/2003.06975)。仓库不含原始照片。
