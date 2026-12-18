# CampusLitter · 校园垃圾检测

1

DDA4220 课程项目。基于 YOLO11n 和 YOLO11s，研究高分辨率训练、细粒度检测分支与少量校园标注如何影响小目标识别和人工复核工作量。

## 期末最终交付物

**课程提交请使用 [final_report_revised.pdf](docs/final_report_revised.pdf)**（NeurIPS 2025 模板，10 页，含团队分工）。[修改前的原稿与期末初版](docs/archive/reports/)已单独归档。

| 产物 | 文件与使用说明 |
| --- | --- |
| 报告源码 | [下载 Overleaf 源码包](docs/final/neurips-source.zip) 后上传到 Overleaf，入口为 `main.tex`。仓库内入口为 [extended.tex](docs/final/extended.tex)，另见[编译说明](docs/final/BUILD.md)。 |
| 公开数据实验 | [中文分析](docs/guides/extended_results.md) · [实验对照表](results/extended/comparison.csv) · [多次续训结果](results/extended/seeds.json) · [复现步骤](docs/guides/reproduce_extended.md) |
| 本校微调与独立测试 | [中文分析与复现](docs/guides/campustaco_final.md) · [汇总指标](results/campustaco_final/comparison.csv) · [逐图结果](results/campustaco_final/per_image.csv) · [误报对照图](results/campustaco_final/paired.png) |
| 校园背景误报测试 | [结果说明](docs/guides/campustaco_final.md#校园背景误报测试) · [汇总指标](results/campustaco_background/comparison.csv) · [逐样本结果](results/campustaco_background/per_crop.csv) |
| Gradio 演示 | [程序入口](tools/app.py) · [本校模式使用说明](docs/guides/demo.md#本校微调)。默认模型为 YOLO11s E9，可切换至本校微调模型 Repeat。 |

**核验结果**只需仓库中的预测归档。使用 Python 3.10 安装[依赖](requirements-final.txt)后，从仓库根目录运行以下命令，无需原图、GPU 或训练权重。

```bash
python tools/eval_campustaco_final.py --from-archive
python tools/background_campustaco.py check
```

**运行演示**需要模型权重。含权重的完整期末项目包保存在本地 `runs/campustaco_final/CampusLitter-final.zip`，未上传至 GitHub。解压并安装依赖后，运行 `python tools/app.py --campustaco --device cpu`，使用 GPU 时将 `cpu` 改为 `0`。两份主要权重分别为 `runs/extended/e9_high/weights/best.pt` 和 `runs/campustaco_final/repeat/weights/last.pt`。

## 本校实拍微调与独立测试

用第 3 批 18 张本校照片完成了三组固定预算的微调。第 1、2 批 16 张照片作为独立测试集。阈值 0.25 下，原始 E9 和等量原图微调均使用 TTA，命中同样的 11/22 个目标和 6/10 个小目标，误报从 **39 降至 11**，AP50 从 0.4564 升至 0.4789。界面阈值 0.475 下误报从 17 降至 6，同时少命中一个小目标。在[背景误报测试](docs/guides/campustaco_final.md#校园背景误报测试)中，E9 和等量原图微调在默认阈值 0.475 下均未对 16 个背景样本报框。

## 公开数据扩展实验 · E7–E16

首先将 YOLO11n 训练到 100 轮。验证集选中第 69 轮，测试 AP50 从 24 轮方案的 0.454 降至 0.430。随后训练 YOLO11s 并在 1280 分辨率续训。使用测试时增强后，三次续训平均 AP50 **0.5020**。阈值 0.25 下，小目标平均召回 **38.6%**，每图平均 **2.24** 个误报。演示使用第一个种子和验证集选出的 0.475 阈值，小目标召回为 27.0%，每图 0.73 个误报。

## 历史版本 · 期末初版

[初版 PDF](docs/archive/reports/final_report.pdf) · [中文结果分析](docs/archive/reports/final_results.md) · [16 组测试结果](results/final/comparison.csv) · [复现说明](docs/archive/reports/reproduce_final.md) · [本地演示](docs/guides/demo.md) · [NeurIPS 源码](docs/archive/reports/final/report.tex)

- 在 206 张 TACO 测试图上，验证集选出的 1280 模型 AP50 为 **0.464**，分数阈值 0.25 下找到 71/333 个小目标，每图 0.80 个误报。
- [HAIDA 校园与海滨航拍子集](results/final/campus_data.md)按视频和日期拆分为 75 帧训练、27 帧验证、132 帧测试。640 模型微调后，瓶子 AP50 从 0.132 升至 0.553。航拍数据只标注瓶子。本校实拍结果见[校园微调分析](docs/guides/campustaco_final.md)。
- 训练记录和预测归档保存在 [results/final/](results/final/)。本地权重位于 `runs/final/<任务>/weights/best.pt`。完整压缩包 `runs/final/CampusLitter-final.zip` 包含 7 份训练权重，Git 不追踪这些二进制模型。

### 运行期末初版

本工作区可直接执行 `.venv/bin/python tools/app.py --device 0`，在浏览器访问 [本机界面](http://127.0.0.1:7860)。仅使用 CPU 时改为 `--device cpu`。界面默认阈值由验证集选择。

在新环境请先按[复现说明](docs/archive/reports/reproduce_final.md)安装依赖。已包含预测记录和用于离线评分的框标注，可先重算指标再决定是否训练。

```bash
python tools/analyze_final.py --from-archive
python tools/check_final.py
python -m unittest discover -s tests -v
```

从原始数据和预训练权重开始完整运行可执行 `bash tools/run_final.sh`。如需单独编译初版，见[报告编译说明](docs/final/BUILD.md)。

## 中期记录

[中期报告（修订版）](docs/archive/coursework/%5Brevised%5Dmidterm_report.pdf) · [开题书](docs/archive/coursework/DDA4220_research_proposal.pdf) · [中期实验与复现命令](docs/archive/coursework/README.md)

下面的命令保留中期实验流程。期末已单独从原图训练，可直接使用上方流程。

### 中期图表

在仓库根目录运行以下命令。建议使用 Python 3.12 和独立虚拟环境。使用 GPU 时，请先安装适配本机的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/make_figures.py
```

测试和绘图都可以离线运行，无需下载照片或模型。绘图脚本读取仓库中的标注和评估记录，在 `runs/figures/` 输出 PDF 和 PNG。

### 中期单类模型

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
| [tools/](tools/) | 下载、预处理、训练、评估、绘图与演示 | 工具源码 |
| [configs/](configs/) | 类别映射、固定的数据划分 | 配置文件 |
| [data/](data/) | TACO 标注、公开数据原图与 YOLO 数据集 | 仅官方标注 |
| [CampusTACO/](CampusTACO/) | 本校数据与标注 | 使用范围见[数据说明](CampusTACO/README.md) |
| [results/](results/) | 报告使用的指标、训练参数和曲线数据 | 实验快照 |
| [docs/](docs/) | 开题书、中期与期末报告、源码及实验说明 | 当前文档 |
| [tests/](tests/) | 数据转换、数据划分和评估测试 | 测试源码 |
| `runs/`、`weights/` | 本地训练、评估、图表和模型文件 | 忽略 |

## 数据来源

标注和类别映射来自 [TACO 上游版本 70479ad](https://github.com/pedropro/TACO/tree/70479ad9adc3da971a8ae75ac97eb1026910eec7)，保留了 [上游许可](licenses/TACO.txt)。数据集论文为 Pedro F. Proença 和 Pedro Simões 的 [TACO: Trash Annotations in Context for Litter Detection](https://arxiv.org/abs/2003.06975)。补充使用 [HAIDA](https://github.com/LiaoSteve/HAIDA-Trash-Dataset-High-Resolution-Aerial-image) 的航拍瓶子标注。TACO 和 HAIDA 的原图需另行下载。
