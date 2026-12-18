# CampusLitter · 项目文档

**期末提交版为 [final_report_extended.pdf](final_report_extended.pdf)**。报告共 10 页，含团队分工。完整交付清单见[项目首页](../README.md#期末最终交付物)。

- [LaTeX 入口](final/extended.tex) · [编译说明](final/BUILD.md) · [Overleaf 源码包](https://raw.githubusercontent.com/isochiot/campus-litter-detection/course-final/docs/neurips-source.zip)
- [本校微调与独立测试](campustaco_final.md) · [校园背景误报测试](campustaco_final.md#校园背景误报测试) · [公开数据分析](extended_results.md) · [复现步骤](reproduce_extended.md) · [演示说明](demo.md#本校微调)

历史版本包括[期末初版 PDF](final_report.pdf)、[初版分析](final_results.md)和[初版复现说明](reproduce_final.md)。

## 中期实验记录

[返回项目首页](../README.md) · [开题书](DDA4220_research_proposal.pdf) · [中期报告（修订版）](%5Brevised%5Dmidterm_report.pdf)

下文以修订版中期报告为准。所有命令从仓库根目录执行。报告指标保存在 [results/](../results/)，新评估和绘图默认写入 `runs/`。

## 实验结果

TACO 共 1,500 张图、4,784 个标注。按拍摄批次和连续文件编号分组后，[完整划分](../configs/splits/full.json)包含 1,095 张训练图、199 张验证图和 206 张测试图。下表使用同一批测试图，共 644 个目标。

| 单类检测实验 | mAP50 | 小目标召回率 | 每图误报数 |
| --- | ---: | ---: | ---: |
| [T0 · YOLO11n，COCO 预训练](../results/baselines.json) | 0.064 | 0.000 | 0.01 |
| [T1 · YOLO-World，10 个提示词](../results/baselines.json) | 0.102 | 0.003 | 0.04 |
| [T2a · YOLO11n，729 张训练图，30 轮](../results/baselines.json) | 0.343 | 0.147 | 0.72 |
| [T2b · YOLO11n，1,095 张训练图，100 轮](../results/baselines.json) | **0.349** | 0.168 | 0.84 |
| [E3 · T2b，缩略图输入 1280](../results/e3_thumb1280.json) | 0.320 | 0.186 | 1.04 |
| [E4 · T2b，320 像素切片，重叠 20%](../results/e4_sahi.json) | 0.327 | **0.243** | 2.62 |

表中使用长边 640 像素的缩略图。召回率和误报数按置信度 ≥ 0.25、IoU ≥ 0.5 计算。**小目标仍最容易漏检**。切片让小目标召回率从 16.8% 提升至 24.3%，但平均每张图多出 1.78 个误报。

E3 还用原图比较了 [640 输入](../results/e3_orig640.json) 和 [1280 输入](../results/e3_orig1280.json)。小目标召回率从 1.6% 提升至 12.7%，整体 mAP50 从 0.343 降至 0.329。按标注框面积小于 32² 像素划分，原图有 63 个小目标，缩略图有 333 个，两组召回率应分开比较。

十类模型的测试结果见修订版表 9。它要求类别也预测正确，指标与上表的单类检测分开看。[训练记录](../results/training/taco_10cls_y11n/results.csv)中的指标来自验证集。

> **复测说明**　原训练日志记录的是 Python 3.12、PyTorch 2.9.1 和 Ultralytics 8.4.211。重构时用 Python 3.10、PyTorch 2.10 和 Ultralytics 8.4.15 在 CPU 上复测，T2b 的 mAP50 是 0.3471。相同环境下，重构前后的 T0、T2a、T2b 指标逐项一致。上表保留报告所用的历史结果。

## 数据与训练

[完整划分](../configs/splits/full.json)保留了[早期子集](../configs/splits/subset.json)中每张图的归属。T2a 使用早期子集的 729 张训练图，T2b 使用完整划分的 1,095 张训练图。两者的训练轮数也不同，因此 0.006 的 mAP50 差值不能单独归因于样本量。

按[首页说明](../README.md)下载原图，生成完整集缩略图并训练 T2b。以下命令用于补齐其余实验的数据和权重。若已有相应的转换目录或模型，可跳过对应步骤。

```bash
# T2a 使用服务器提供的早期缩略图
python tools/download_parallel.py --size 640
python tools/taco2yolo.py --source thumb640 --map map_1 --reuse-split configs/splits/subset.json --out data/yolo_1cls
python tools/train.py --data data/yolo_1cls/data.yaml --name taco_1cls_y11n --epochs 30 --patience 15

# E3 使用原图坐标系
python tools/taco2yolo.py --source orig --map map_1 --reuse-split configs/splits/full.json --out data/yolo_1cls_orig

# 十类诊断
python tools/taco2yolo.py --source thumb640x --map map_10 --reuse-split configs/splits/full.json --out data/yolo_10cls_full
python tools/train.py --data data/yolo_10cls_full/data.yaml --name taco_10cls_y11n --epochs 80 --patience 20
```

[训练记录](../results/training/)按实验名保存参数和每轮验证指标，已将机器上的绝对路径改为仓库相对路径。十类实验设置上限为 80 轮，实际在第 54 轮早停。三次训练均使用 YOLO11n、640 输入、批大小 16 和随机种子 0。

## 单类评估

[模型配置](../tools/evaluation.py)中的 T0 和 T1 使用预训练权重，T2a 和 T2b 分别读取 `runs/detect/taco_1cls_y11n/weights/best.pt` 和 `runs/detect/taco_full_y11n/weights/best.pt`。如果重新训练生成了带编号的新目录，请核对实际使用的权重。T1 需要 CLIP，首次运行可能需要联网。只评估完整集微调模型时可指定 `--models T2b`。

```bash
python tools/eval_suite.py --models T0,T1,T2a,T2b --split test
python tools/eval_suite.py --models T2b --imgsz 1280 --out runs/eval/e3_thumb1280.json
python tools/eval_suite.py --models T2b --dataset data/yolo_1cls_orig --imgsz 640 --out runs/eval/e3_orig640.json
python tools/eval_suite.py --models T2b --dataset data/yolo_1cls_orig --imgsz 1280 --out runs/eval/e3_orig1280.json
python tools/eval_sahi.py --slice 320 --overlap 0.2
python tools/make_figures.py --results runs/eval/baselines.json
```

[常规评估](../tools/eval_suite.py)和[切片评估](../tools/eval_sahi.py)分别默认输出 `runs/eval/baselines.json` 和 `runs/eval/e4_sahi.json`。两者均把检测框合并到单一垃圾类别，不能用于十类 AP。若需要检查单张预测框，[eval_zeroshot.py](../tools/eval_zeroshot.py) 支持 `--save-vis`，其默认数据集是早期子集。
