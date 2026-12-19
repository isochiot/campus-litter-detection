# TACO 与 HAIDA 实验复现

[项目首页](../../README.md) · [期末报告](../final_report_revised.pdf) · [中文分析](extended_results.md) · [校园微调](campustaco_final.md)

## 离线复算

按 [README](../../README.md) 安装 `requirements-eval.txt`。在项目根目录运行 `python tools/verify.py` 可在临时目录中核验报告。若要更新当前目录的指标、配对结果和图表，按顺序执行以下命令。归档的 NPZ 含原图坐标预测框、分数、类别、图像 ID、视图数和耗时，评分使用配套的 COCO 框标注。

```bash
python tools/analyze_final.py --from-archive
python tools/check_final.py
python tools/eval_extended.py --from-archive
python tools/check_extended.py
python tools/paired_extended.py
python tools/plot_extended.py
python tools/tables_extended.py
```

`eval_extended.py --from-archive` 默认重算所有 24 项，末尾也可追加评估名，如 `e9_high e9_tta`。`check_extended.py` 会独立复核记录，若本地有权重，也会校验其 SHA-256。`plot_extended.py` 使用归档重画训练曲线，存在 `data/e5_1/images/test/` 时还会重画三张 TACO 示例。图中的 Gradio 截图和正文内手写的数值需另行核对。报告编译见 [BUILD.md](../final/BUILD.md)。

## 用已有权重重新推理

在新目录解压 `CampusLitter-final.zip`，进入解压目录并运行 `sha256sum -c SHA256SUMS`。压缩包提供 17 份公开数据模型权重和训练日志。按 [README 第 3 节](../../README.md#3-在-gpu-上复现实验)安装 CUDA 环境，准备下节所列的 TACO 和 HAIDA 原图。以下命令会更新解压目录中的预测与表格，保留原压缩包即可随时查阅原始结果。

先按固定划分生成数据。已经生成过 `data/e5_1`、`data/e5_10`、`data/campus` 和 `data/e5_broad` 的工作副本可跳过此步骤。

```bash
python tools/prepare_final.py
python tools/prepare_campus.py
python tools/prepare_joint.py
```

先备份原表，再对验证集和测试集逐图推理。以下命令不启动训练。

```bash
for study in final extended; do
    cp -n "results/$study/comparison.csv" "runs/$study/report.csv"
done
python tools/predict_final.py --device 0
python tools/analyze_final.py
python tools/check_final.py
python tools/eval_extended.py --infer-all --device 0
python tools/check_extended.py
python tools/paired_extended.py
python tools/tables_extended.py
```

全部命令成功后，在同一目录运行下列检查。输出列出与原表有差异的配置和字段，空列表表示检测指标完全相同。时延与显存按本机实测值保存在新表中。三次 E9 续训权重的平均表现见 `results/extended/seeds.json`。

```bash
python - <<'PY'
import csv
from pathlib import Path

def read(path):
    with Path(path).open() as f:
        return {r["case"]: r for r in csv.DictReader(f)}

for study in ("final", "extended"):
    old = read(f"runs/{study}/report.csv")
    new = read(f"results/{study}/comparison.csv")
    assert old.keys() == new.keys()
    print(study, [(case, key) for case in old for key in old[case]
                  if not key.endswith(("_ms", "_MiB")) and old[case][key] != new[case][key]])
PY
```

## 从原图训练

使用 [README](../../README.md) 的 CUDA 环境和 `requirements.txt`。完整流程在新目录运行，避免归档评分文件与新权重混用。

1. TACO 的 1,500 张照片按 [官方标注](../../data/annotations.json) 中的 `file_name` 放在 `data/batch_*/`。运行 `python tools/download_parallel.py` 可从标注中的链接下载原图并跳过已有文件。下载失败可用相同命令重试。若链接失效，请补齐原文件或提供全部六个 `TACO_??_of_06.zip`，不要用缺图子集代替。
2. [HAIDA 原版](https://github.com/LiaoSteve/HAIDA-Trash-Dataset-High-Resolution-Aerial-image)由 [prepare_campus.py](../../tools/prepare_campus.py) 下载，解压需要支持 PPMd 的 `bsdtar`。自动下载不可用时，可将作者的 `HAIDA.zip` 放入 `data/`。请核对[校验值与数据统计](../../results/final/campus_data.json)，HAIDA2 使用其他标注。
3. 训练脚本会下载 [YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 和 [YOLO11s](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt)。也可预先放入 `weights/`。占用显存较多的阶段使用 1280 输入、批量 4 和混合精度，TACO 部分任务使用内存缓存。
4. 运行 `python tools/retrain.py --out runs/retrain`。脚本在新目录中执行下表各阶段，并继续[校园两折开发和独立测试](campustaco_final.md#重新训练)。Linux 下通过符号链接读取原图或压缩包。不要在运行过程中移动源文件。

## 分步运行公开数据实验

若仅重训公开数据，在**单独的工作副本**中完成数据准备后运行下面的命令。它们会写入该副本的 `results/` 和 `docs/final/`。不要与一键重训同时运行。

```bash
bash tools/run_final.sh
bash tools/run_extended.sh
bash tools/run_confirmations.sh
python tools/check_extended.py
python tools/paired_extended.py
python tools/plot_extended.py
python tools/tables_extended.py
```

| 阶段 | 输出与作用 |
| --- | --- |
| [run_final.sh](../../tools/run_final.sh) | 转正、长边缩至最多 1280，按[固定划分](../../configs/splits/full.json)生成单类与十类数据。审计近重复场景并准备 HAIDA。训练 Source、High、Ten、Adapt 和 Adapt High，评估[11 组基线和迁移配置](../../results/final/comparison.csv)。 |
| [run_extended.sh](../../tools/run_extended.sh) | E7–E16 及整图对照。模型、日志写入 `runs/extended/`，训练参数、评估与预测写入 [results/extended/](../../results/extended/)。 |
| [run_confirmations.sh](../../tools/run_confirmations.sh) | 评估 E9 的 TTA，固定父权重，用种子 43、44 重复高分辨率续训和两种推理。 |
| [paired_extended.py](../../tools/paired_extended.py) | 输出[配对重采样区间](../../results/extended/paired.csv)和[跨种子统计](../../results/extended/seeds.json)。 |

三个 Bash 脚本默认使用 GPU 0，按顺序执行。已有完整任务可复用，未完成的同名训练目录会导致脚本停止。重试时先保留该目录及日志，换一个新的输出目录即可从头运行。不同 GPU、缓存和库版本可能改变选中的父模型或轮次。离线复算读取已有时延，重新测量速度需在目标设备上推理。

## 基线与航拍迁移

- Source 使用 COCO 预训练 YOLO11n，在 640 训练 24 轮。High 从 Source 开始，1280 续训 8 轮。Ten 从 Source 开始，在十类标签上训练 16 轮。`ten.pooled` 在忽略类别时统计定位命中数。报告的六类结果来自 [E15](../../results/extended/scores/e15_broad.json) 的 `ten_in_six` 和 `metrics`。
- `transfer` 和 `transfer_high` 分别直接迁移 Source 和 High。`adapt` 和 `adapt_high` 各在 75 帧 HAIDA 上微调 20 轮。`_tile` 后缀表示加入切片，`bottles` 只保留 Ten 的瓶子预测，`retention` 将 640 航拍微调模型放回 TACO 测试。
- [HAIDA 数据说明](../../results/final/campus_data.md)列出了视频与日期划分。pLitterStreet 只做了[标签兼容性检查](../../results/final/streets.json)，可用 `python tools/audit_street.py` 复核排除依据。训练和评分均无需街景数据。

## 实验对照

- **E7、E8** 使用 COCO 预训练的 YOLO11n、YOLO11s，从头执行各自的 100 轮微调。640 基准尺寸，15% 多尺度扰动，AdamW，初始学习率 0.0015，batch 16，随机种子 42，最后 4 轮关闭 Mosaic。E7 与 24 轮的 Source 对比。线性学习率计划随总轮数改变，两次训练的前 24 轮不完全等同。两份最佳权重各按 640、1280 推理。
- **E9** 以 197 张去重验证图的 640 AP50 在 source、E7、E8 中选父模型，续训 1280，batch 4，初始学习率 0.0005，最多 40 轮，连续 12 轮无改善时提前停止。分别在 1280 与 640 推理。
- **E10–E13** 统一以原 24 轮 source 为起点，在 640 使用 AdamW、初始学习率 0.0005、batch 16，名义批量 64。整图对照 control20 和 P2 各 20 轮。切片混合与过采样加粘贴各 10 轮，训练图翻倍，预热和关闭 Mosaic 的轮数也相应减半。困难背景组增加 130 张图，运行 18 轮。各组训练批次约为 1,370–1,386。训练图中的物体数量、上下文和类别频率仍有差异。
- **E14** 从同一 source 出发，在 1,095 张 TACO 训练图中加入 75 帧 HAIDA 训练图，640 续训 20 轮。检查点选择沿用 TACO 验证集。分别在 TACO 全类别单类定位和 HAIDA 瓶子定位上评估。
- **E15** 从同一 source 出发，沿用此前十类训练的 16 轮与学习率。按原框映射为六类，同时把十类模型输出映射为同一六类评分。合并标签后不重新做 NMS。
- **E16** 在同一 CUDA 设备上评估 E7、E8 和 E9 的 FP16 权重推理。逐个模型与同一检查点、同一输入尺寸的 FP32 对照。训练阶段的 AMP 与推理精度是两项设置。

## 数据准备与防泄漏

[切片构造规则](../../results/extended/tiles.md)、[过采样与粘贴规则](../../results/extended/paste.md)、[联合数据与六类映射](../../results/extended/joint_data.md)分别说明了训练样本的来源。仅在训练集生成训练切片、粘贴样本和困难背景，按原始测试整图计分。两对已知训练与验证近重复仍可能影响最佳轮次，配置选择和阈值拟合均剔除这两张验证图。

E13 使用 [prepare_negatives.py](../../tools/prepare_negatives.py)。对每张训练图，从边长至多 480、与所有框留有至少 8 像素间隔的候选窗口内，用固定随机种子选取至多一处。837 张图有候选窗口。用 24 轮 source 在 CPU 上给窗口评分，按最大预测分数降序排列。目检前 192 个窗口，保留 130 个无明显垃圾的困难背景。漏标的微小物体仍可能存在。脚本默认重放[已复核的固定 ID](../../configs/splits/negatives.json)，`python tools/prepare_negatives.py --mine` 另可重新生成评分和复核拼图。新训练的 source 权重会导致排名变化。

## 结果解读

每组最佳权重由训练器的验证 AP50–95 选择。训练曲线来自 199 张图。统一评估时，将输入改为方形填充，使用 COCO API，配置和置信度阈值在剔除 2 张近重复图片后的 197 张验证图上确定。206 张 TACO 测试图始终不参与梯度更新。期中以来多次查看同一测试集，本轮是探索性比较。今后仍需全新测试集检验泛化能力。

`fixed` 使用置信度 0.25、IoU 0.5 匹配，按统一长边 640 下真值框面积小于 1,024 划分小目标。`policies.global` 和 `policies.size` 分别使用验证集选出的全局阈值和分尺寸阈值。`paired_vs_source` 是与 24 轮 source 的配对重采样区间，基于 25 个测试组的 2,000 次有放回抽样。时延为单图处理的中位数和 95 分位数，含图像预处理、模型前向、NMS 与输出传回 CPU，排除磁盘读取、JPEG 解码和页面渲染。
