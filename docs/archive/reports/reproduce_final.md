# 期末实验复现

期末工作对应[修订版期中报告](../coursework/%5Brevised%5Dmidterm_report.pdf)第 6 节。所有路径相对仓库根目录。训练使用单张 RTX 4060 Laptop 8 GB，Python 3.10.19、PyTorch 2.5.1+cu121 和 Ultralytics 8.4.236。无需中期权重。

## 使用现有结果

- 阅读 [NeurIPS 版 PDF](final_report.pdf)，重新排版初版的步骤见[编译说明](../../final/BUILD.md)。
- [comparison.csv](../../../results/final/comparison.csv) 汇总每个配置在独立测试集上的指标。[metrics.json](../../../results/final/metrics.json) 另含验证集决策、各组指标、逐阈值结果、校准及重采样区间。[classes.csv](../../../results/final/classes.csv) 为十类明细。[training](../../../results/final/training/) 按训练任务保存逐轮日志和参数。
- 本工作区已生成 `runs/final/<任务名>/weights/best.pt` 和 `last.pt`，以及 `weights/yolo11n.pt`。Git 不追踪训练权重、下载的照片或 Python 环境。在本工作区运行 `.venv/bin/python tools/app.py --device 0`，然后在浏览器访问 [本机界面](http://127.0.0.1:7860)。[界面说明](../../guides/demo.md) 也提供 CPU 选项。

## 从数据和预训练权重重跑

以下命令用于新环境。已配置项目环境时直接激活即可。先按本机 GPU 选择 PyTorch 和 torchvision，以下版本对应本次实验。另需支持 PPMd 的 `bsdtar`，Ubuntu 的包名为 `libarchive-tools`。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-final.txt
python -m unittest discover -s tests -v
bash tools/run_final.sh
```

将本次提供的六个 `TACO_01_of_06.zip` 至 `TACO_06_of_06.zip` 放在项目根目录。若已有解压后的 `data/batch_*/` 也可直接使用。没有压缩包时可先运行 `python tools/download_parallel.py --size orig` 从标注中的链接获取原图。脚本从 [Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 下载预训练模型，从 [HAIDA 作者仓库](https://github.com/LiaoSteve/HAIDA-Trash-Dataset-High-Resolution-Aerial-image) 指向的存储下载原版压缩包。详见[校园数据分组和来源](../../../results/final/campus_data.md)。另可执行 `python tools/audit_street.py` 复核 pLitterStreet 标签兼容性，街景数据不参与训练。

`run_final.sh` 复用已完整生成的训练任务，拒绝覆盖未完成的同名训练目录，会重新推理并更新结果、权重配置和图表。保留原结果时请在另一工作目录复跑。每次重跑须核对报告中的分析文字和截图，数值表与图脚本不会替换正文。固定种子不能消除所有 GPU、缓存与环境差异。

## 拆分执行

```bash
# 数据准备
python tools/prepare_final.py
python tools/audit_taco.py
python tools/prepare_campus.py  # 仅首次，已存在 data/campus 时跳过

# 训练。已有 weights/yolo11n.pt 时从这里开始
for job in source high p2 control ten adapt adapt_high; do
  python tools/train_final.py "$job" --device 0
done

# 模型推理和离线分析
python tools/predict_final.py --device 0
python tools/analyze_final.py
python tools/check_final.py
python tools/figures_final.py
```

离线复核只需执行 `python tools/analyze_final.py --from-archive` 和 `python tools/check_final.py`。CPU 即可，不需要下载模型或照片。评估优先读取本地转换后的标注，缺失时从 `results/final/ground_truth/` 读取归档的 COCO 框和图像尺寸。运行 `python tools/figures_final.py` 另需转换后的 TACO 测试图，供报告图 5 的案例使用。图 6 是实际浏览器截图，见[本地演示](../../guides/demo.md)。

NPZ 内 `boxes` 每行依次为原始评估图 ID、左上角 x/y、右下角 x/y、原始分数、从 0 开始的类别。空预测图仍记录在 `ids` 中。`views` 和 `ms` 分别为视图数与耗时。各配置 JSON 含权重 SHA-256。校准、阈值、置信区间均可从这些记录重算。

## 结果字段与模型对应

| 评估名 | 训练权重与测试设置 |
| --- | --- |
| source | TACO 多尺度 24 轮，640 |
| control、up | Source 后固定 640 再训 8 轮，分别以 640、1280 推理 |
| high、down、tta | Source 后固定 1280 再训 8 轮，分别以 1280、640、1280 多尺度增强推理 |
| p2 | 由 `tools/train_final.py` 的 `extend_p2` 为 Source 加入步长 4 的检测分支，640 再训 8 轮 |
| ten | Source 转为十类再训 16 轮，同时按原类别与合并类别计分 |
| transfer、transfer_tile | Source 直接迁移至 HAIDA，整图及整图加切片 |
| adapt、adapt_tile | Source 用 75 帧 HAIDA 微调 20 轮，整图及整图加切片 |
| transfer_high、adapt_high | 1280 下 High 直接迁移及再微调 20 轮 |
| bottles | ten 仅保留 Bottle 预测，在 HAIDA 上评估 |
| retention | 将 640 航拍微调模型返回 TACO，评估通用定位能力的变化 |

表中 `AP` 为 COCO AP50–95，`APs` 为相同 IoU 范围的小目标 AP。固定点 `fixed` 使用分数不低于 0.25、IoU 不低于 0.5，每个目标最多匹配一次。`policies` 的两项阈值分别用于预测小框和其他框。`calibration` 在原始分数不低于 0.05 的固定候选集上对比。尺寸统一按长边 640 的连续坐标计算。

单类 `errors.size` 中，TACO 结果相对 control，HAIDA 结果相对 transfer，`gained` 和 `lost` 基于相同真值 ID 统计。`fp_by_max_iou` 按与任一真值的最大重叠划分，background 为低于 0.1，partial 为 [0.1, 0.5)，overlap 为至少 0.5 的未匹配框。十类表中 named、pooled、single 均为真阳性个数，依次来自严格分类、把同一批预测合并为单类、验证集选定的通用检测器。

## 交付文件

- `runs/final/CampusLitter-final.zip` 收录期末报告、LaTeX 源码、数据划分、代码、7 份最佳权重、训练记录、推理记录和评分所需的框标注。解压后在新环境中安装依赖即可离线复核指标及运行界面。压缩包省略原始照片、初始预训练权重、末轮权重和虚拟环境。完整重训时请另开工作目录，使用原始数据，并移走解压得到的 `runs/final/<任务名>` 训练文件夹，否则脚本会复用已有最佳模型。
- `runs/final/neurips-source.zip` 可作为独立 LaTeX 工程打开，主文件为 `report.tex`，编译器为 pdfLaTeX。课程报告采用官方 NeurIPS 2026 的具名预印本格式。
