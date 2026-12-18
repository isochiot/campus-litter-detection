# 扩展实验 E7–E16 的复现

最新版期末报告另含[本校照片微调、固定测试及复现步骤](campustaco_final.md)。完整项目包位于 `runs/campustaco_final/CampusLitter-final.zip`。以下说明保留 E7–E16 的归档路径。

[扩展版报告](../final_report_revised.pdf) · [中文解读](extended_results.md) · [原实验复现](../archive/reports/reproduce_final.md) · [指标汇总](../../results/extended/comparison.csv) · [训练日志与参数](../../results/extended/training/) · [验证和测试评分](../../results/extended/scores/)

本轮在期末初版基础上增加训练轮数、模型容量、数据增强和部署对照。旧版 `runs/final` 与 `results/final` 保留，扩展实验写入 `runs/extended` 与 `results/extended`。下列命令从项目根目录运行。

## 实测硬件与计时

期末训练和推理使用单张 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB），无需云端推理。中期的 4 GB 设备约束已随硬件升级修订。以 1280 像素输入、FP32、三尺度 TTA、逐张推理的中位时延 ≤ 50 ms 作为期末速度目标。[中文分析](extended_results.md)给出三次续训的时延和显存结果。归档中的 `ms` 对应原设备的逐图耗时，离线重算指标沿用这些记录。在其他设备测量速度时需重新运行推理。

## 交付包

本地 `runs/extended/CampusLitter-extended.zip` 随附 19 份期末最佳权重、两份 COCO 预训练权重、训练日志、评估预测、报告和源码。解压后可用 `sha256sum -c SHA256SUMS` 校验文件。压缩包省略原始照片、训练中间权重和虚拟环境。安装依赖后，可直接运行 `python tools/app.py --extended --device cpu`。需要修改报告时见[编译说明](../final/BUILD.md)。

## 仅重算评估结果

归档包含每张图像的预估框、分数、类别、延迟、图像 ID，以及评分所需的 TACO 和 HAIDA 框标注。依赖安装见[原实验复现](../archive/reports/reproduce_final.md)。下列命令不需要 GPU 或训练图片。第二条命令会更新扩展版的指标文件。

```bash
source .venv/bin/activate
python tools/eval_extended.py --from-archive $(PYTHONPATH=tools python -c 'from eval_extended import EXPERIMENTS; print(" ".join(EXPERIMENTS))')
python tools/check_extended.py
python tools/paired_extended.py
python tools/plot_extended.py
python tools/tables_extended.py
bash docs/final/build.sh --extended
python -m unittest discover -s tests -v
```

## 继续或重跑训练

需要原版的 24 轮权重 `runs/final/source/weights/best.pt`、`weights/yolo11n.pt`、TACO 原图和已经转换的 `data/e5_1`、`data/e5_10`、`data/campus`。如果在全新目录只有源码和初始数据，先按原复现说明运行 `bash tools/run_final.sh`。

```bash
source .venv/bin/activate
bash tools/run_extended.sh
bash tools/run_confirmations.sh
python tools/check_extended.py
python tools/paired_extended.py
python tools/plot_extended.py
python tools/tables_extended.py
bash docs/final/build.sh --extended
```

[顺序脚本](../../tools/run_extended.sh)先执行 E7，再下载 YOLO11s 并核对 SHA-256，随后依次完成 E8–E16。第二个脚本补做 E9 多尺度测试时增强（TTA）和两个独立续训随机种子。后者固定同一份 E8 父权重，重复的是 1280 续训部分。默认使用 GPU 0，可通过 `DEVICE` 指定。第一个脚本会复用已完成的训练、已有数据和与权重校验和匹配的预测。第二个脚本复用已完成的训练，并重新执行对应的五项推理。若要重新训练或使用不同的数据或超参数，请新建工作副本，保留原始实验与数据准备结果，移出副本中的 `runs/extended` 和 `results/extended/{training,scores,predictions}`。同一目录不要同时启动两个顺序脚本。

单独重跑第一个实验时，先确保新工作目录对应的输出目录尚不存在。

```bash
python tools/train_extended.py e7_n100 --device 0
python tools/eval_extended.py e7_n100 --device 0
```

## 实验对照

- **E7、E8** 使用 COCO 预训练的 YOLO11n、YOLO11s，从头执行各自的 100 轮微调。640 基准尺寸，15% 多尺度扰动，AdamW，初始学习率 0.0015，batch 16，随机种子 42，最后 4 轮关闭 Mosaic。E7 对比初版 24 轮的 source。线性学习率计划随总轮数改变，两次训练的前 24 轮不完全等同。两份最佳权重各按 640、1280 推理。
- **E9** 以 197 张去重验证图的 640 AP50 在 source、E7、E8 中选父模型，续训 1280，batch 4，初始学习率 0.0005，最多 40 轮，连续 12 轮无改善时提前停止。分别在 1280 与 640 推理。
- **E10–E13** 统一以原 24 轮 source 为起点，在 640 使用 AdamW、初始学习率 0.0005、batch 16，名义批量 64。整图对照 control20 和 P2 各 20 轮。切片混合与过采样加粘贴各 10 轮，训练图翻倍，预热和关闭 Mosaic 的轮数也相应减半。困难背景组增加 130 张图，运行 18 轮。各组训练批次约为 1,370–1,386。训练图中的物体数量、上下文和类别频率仍有差异。
- **E14** 从同一 source 出发，在 1,095 张 TACO 训练图中加入 75 帧 HAIDA 训练图，640 续训 20 轮。检查点选择沿用 TACO 验证集。分别在 TACO 全类别单类定位和 HAIDA 瓶子定位上评估。
- **E15** 从同一 source 出发，沿用此前十类训练的 16 轮与学习率。按原框映射为六类，同时把旧十类模型输出映射为同一六类评分。合并标签后不重新做 NMS。
- **E16** 在同一 CUDA 设备上评估 E7、E8 和 E9 的 FP16 权重推理。逐个模型与同一检查点、同一输入尺寸的 FP32 对照。训练阶段的 AMP 与推理精度是两项设置。

## 数据准备与防泄漏

[切片构造规则](../../results/extended/tiles.md)、[过采样与粘贴规则](../../results/extended/paste.md)、[联合数据与六类映射](../../results/extended/joint_data.md)分别说明了训练样本的来源。只对训练集执行切片、粘贴和困难背景挖掘，按原始测试整图计分。两对已知训练与验证近重复仍可能影响最佳轮次，配置选择和阈值拟合均剔除这两张验证图。

E13 使用 [prepare_negatives.py](../../tools/prepare_negatives.py)。对每张训练图，从边长至多 480、与所有框留有至少 8 像素间隔的候选窗口内，用固定随机种子选取至多一处。837 张图有候选窗口。用 24 轮 source 在 CPU 上给窗口评分，按最大预测分数降序排列。目检前 192 个窗口，保留 130 个无明显垃圾的困难背景。漏标的微小物体仍可能存在。脚本默认重放[已复核的固定 ID](../../configs/splits/negatives.json)，`python tools/prepare_negatives.py --mine` 另可重新生成评分和复核拼图。新训练的 source 权重会导致排名变化。

## 结果解读

每组最佳权重由训练器的验证 AP50–95 选择。训练曲线来自 199 张图。统一评估时，将输入改为方形填充，使用 COCO API，配置和置信度阈值在剔除 2 张近重复图片后的 197 张验证图上确定。206 张 TACO 测试图始终不参与梯度更新。期中以来多次查看同一测试集，本轮是探索性比较。今后仍需全新测试集检验泛化能力。

`fixed` 使用置信度 0.25、IoU 0.5 匹配，按统一长边 640 下真值框面积小于 1,024 划分小目标。`policies.global` 和 `policies.size` 分别使用验证集选出的全局阈值和分尺寸阈值。`paired_vs_source` 是与 24 轮 source 的配对重采样区间，基于 25 个测试组的 2,000 次有放回抽样。时延为单图处理的中位数和 95 分位数，含图像预处理、模型前向、NMS 与输出传回 CPU，排除磁盘读取、JPEG 解码和页面渲染。
