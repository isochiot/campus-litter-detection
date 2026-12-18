# CampusTACO v0.3 开发集双向交叉评估

仅使用开发集的 18 张原图、23 个实例和由这些原图生成的增强样本。A 折为 000017–000027（图像 ID 1516–1526，11 张，13 个框），B 折为 000028–000034（图像 ID 1527–1533，7 张，10 个框）。每折各有两个小目标。测试集全程封存。

## 结果

每张原图计分一次。AP50 和 AP 都按百分数列出。AP 指 COCO IoU 0.50 至 0.95 的平均精度。每个阈值下按顺序列出命中数、误报数和小目标命中数。

| 方案 | 合并 AP50 | 合并 AP | 留出 A 的 AP50 | 留出 B 的 AP50 | 阈值 0.25 | 阈值 0.475 |
|---|---:|---:|---:|---:|---:|---:|
| E9 基线 | 86.81 | 71.06 | 84.16 | 90.45 | 20 / 11 / 1 | 19 / 3 / 1 |
| 等量原图重复 | 85.84 | 69.69 | 83.50 | 88.74 | 19 / 3 / 1 | 19 / 3 / 1 |
| 完整增强 | 88.21 | 70.01 | 84.16 | 91.85 | 21 / 19 / 2 | 19 / 9 / 1 |
| 减量增强（探索性） | 87.39 | 72.43 | 83.50 | 92.12 | 20 / 15 / 2 | 19 / 6 / 1 |

在阈值 0.25，完整增强相对等量原图多检出 B 折的 4826 和 4829 两个实例，后者为小目标，同时多出 16 个误报。看到完整增强组的误报后，追加了减量增强组。减量组保留了对 4829 的命中，相对完整增强少 4 个误报，也漏掉了 4826。在 0.475 下四组均命中同样的 19 个实例，其中只有 4833 为小目标。

这是单种子、小样本开发集探索。一个小目标的命中变化就会使小目标召回率改变 25 个百分点。减量组的结果经过同一批数据反馈，使用时需标注探索性。本次按图像编号分折，未证明拍摄场景彼此独立。数据量与划分都不足以估计部署表现或把差异归因于某个单独的增强操作。

## 训练协议

- E9 基线直接使用种子 42 的 `runs/extended/e9_high/weights/best.pt`。三种微调方案分别从这一权重开始，训练 A 后仅对 B 评分，再从同一初始权重训练 B 后仅对 A 评分。表中“留出 A”对应训练 B。验证只使用原图。原始图像、增强样本和所有粘贴供体均按来源折隔离。
- 每张原图固定 8 个训练条目。`repeat` 重复 8 次原图。`augmented` 各使用 1 次 orig、view1、view2、mix1、mix2、neg、paste1、paste2。`mild` 将 paste1、paste2 位置换成 orig，合计每张原图使用 3 次 orig。对应三组分别有 184、223、215 个训练框，其中粘贴框为 0、108、54 个。这些数值是两折每轮条目之和，独立原图数始终为 18。
- 固定训练 5 轮，1280 像素，batch 和 nbs 均为 4，AdamW 初始学习率 0.0001，freeze=10，AMP，种子 42。A 折 88 条、110 次更新，B 折 56 条、70 次更新。在线扰动为水平翻转概率 0.5 和 HSV 幅度 0.005、0.15、0.15。关闭在线 Mosaic、MixUp、CutMix、复制粘贴、缩放、平移和旋转等。离线样本中的裁剪与粘贴保留。
- 所有微调仅保存第 5 轮 EMA 权重 `last.pt`。Ultralytics 在末轮执行原生验证，先前各轮 CSV 验证栏的零表示未评估。训练过程没有按验证表现选择轮次。报告采用另外运行的统一 FP32 推理结果。
- 用 `predict_final.predict_one` 进行 1280 像素、三视图 TTA、整图推理，候选置信度下限 0.001，NMS IoU 0.7，每图至多 300 框。按 `final_metrics` 的定义将每张原图长边归一为 640，使用框面积。小目标面积小于 1024。先合并所有留出预测，再运行 COCO 评估，按图最多计 100 框。固定阈值的命中数由 `Review` 按置信度降序、IoU 至少 0.5 的一对一匹配计算。

## 复算与复现

进入项目根目录。仅复算分数时，可使用 CPU 和本目录中的归档，不需要照片、模型权重或 GPU。

```sh
.venv/bin/python -B tools/pilot_campustaco.py --stage score
```

从头训练时，在独立的干净项目副本中准备好 `runs/campustaco_v03/dev/`、`data/campustaco_aug/` 和上述 E9 权重，确保 `runs/campustaco_pilot/` 与 `results/campustaco_pilot/` 尚未生成。可按顺序运行以下各阶段，或使用一次 `--stage all --device 0 --check-local`。程序会拒绝覆盖已有训练和预测。

```sh
.venv/bin/python -B tools/pilot_campustaco.py --stage controls --device 0
.venv/bin/python -B tools/pilot_campustaco.py --stage augmented --device 0
.venv/bin/python -B tools/pilot_campustaco.py --stage mild --device 0
.venv/bin/python -B tools/pilot_campustaco.py --stage score --check-local
```

`--check-local` 额外核对实际训练目录下的图像、标签和末轮权重。原实验使用 NVIDIA GeForce RTX 4060 Laptop GPU、PyTorch 2.5.1+cu121 与 Ultralytics 8.4.236。

- `ground_truth.json` 记录开发集原图尺寸、哈希和原坐标框。`predictions/*.npz` 的 ids 包含全部评分图像，boxes 七列依次为图像 ID、左上角 x、左上角 y、右下角 x、右下角 y、置信度、从 0 起的类号。对应 JSON 保存推理参数、权重路径和哈希。
- `training/` 包含六次微调的参数、逐轮统计、图片与标签清单、来源标注和权重摘要。`local_checks.json` 汇总本地文件检查。`runs/campustaco_pilot/*_train*/weights/last.pt` 是微调末轮权重。
- `comparison.csv` 含逐折与合并指标，AP 与召回率等使用 0 到 1 比例。`metrics.json` 给出 COCO 统计、各阈值命中标注 ID 和逐个误报所在的图像 ID。
