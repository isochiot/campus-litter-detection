# CampusLitter · 校园垃圾检测

DDA4220 期末项目。我们用 YOLO11n 和 YOLO11s 比较不同分辨率下的小目标召回率，再用 18 张校园照片微调，观察人工复核时能少看多少误报框。

[期末报告 PDF](docs/final_report_revised.pdf) · [GPU 复核结果](docs/guides/verification.md) · [公开数据实验](docs/guides/reproduce_extended.md) · [校园实验](docs/guides/campustaco_final.md) · [演示说明](docs/guides/demo.md) · [报告源码与编译](docs/final/BUILD.md)

在 16 张留出的校园照片上，通用模型 E9 和重复原图微调的 Repeat 使用相同的三尺度测试时增强（TTA）。阈值为 0.25 时，两者命中同样的 11 件垃圾，**误报从 39 个降到 11 个，待复核框从 50 个降到 22 个**。其中一张照片贡献了一半的误报降幅。

| 模型 | 阈值 | 命中 / 22 | 小目标命中 / 10 | 误报 | 待复核框 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E9 | 0.250 | 11 | 6 | 39 | 50 |
| Repeat | 0.250 | 11 | 6 | 11 | 22 |
| E9 | 0.475 | 10 | 5 | 17 | 27 |
| Repeat | 0.475 | 9 | 4 | 6 | 15 |

## 1. 克隆后复算报告结果

推荐从这里开始。以下命令在 Linux 或 WSL 的 Bash 中运行，使用 Python 3.10。安装依赖后可完全离线复算，无需训练权重、GPU 或额外下载照片。

```bash
git clone https://github.com/isochiot/campus-litter-detection.git
cd campus-litter-detection
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
python tools/verify.py
```

[核验脚本](tools/verify.py)在临时目录读取归档的检测框和标注，检查 11 组基线、24 组扩展配置、校园两折试验、独立测试及背景裁片。它会比对 8 份自动生成的 LaTeX 表格与配对统计，不改写仓库中的结果。成功时末行显示 `Verified 8 generated report tables and the paired comparisons.`。时延和显存来自原实验记录。

只看开头的校园对比，可用下面的命令独立重算 AP50 和各阈值的计数，查看 `e9_tta` 与 `repeat_tta` 行。

```bash
python tests/test_campustaco_final.py --summary
```

## 2. 运行照片检测界面

**Git 仓库不含 `.pt` 权重。** 如果拿到带权重的 `CampusLitter-final.zip`，请解压并在解压目录中运行 `sha256sum -c SHA256SUMS`，然后安装完整依赖。这个包不含原始照片，演示可以上传自己的图片。只有源码时，可按第 3 节训练。使用已有权重时，路径如下。

| 界面模式 | 相对项目根目录的文件 |
| --- | --- |
| 单类检测 E9，启动必需 | `runs/extended/e9_high/weights/best.pt` |
| 本校微调 Repeat，使用 `--campustaco` 时必需 | `runs/campustaco_final/repeat/weights/last.pt` |

```bash
python -m pip install -r requirements.txt
python tools/app.py --campustaco --device cpu
```

打开 [本机界面](http://127.0.0.1:7860)，上传照片并点击「检测照片」。只有 E9 时去掉 `--campustaco`。使用首张 CUDA 显卡时改为 `--device 0`。切换模型后需重新检测，拖动阈值滑块可直接筛选缓存的框。

可用仓库中的 [第 4 张校园照片](CampusTACO/campus_01/000004.jpg)对照报告。用 Repeat 把阈值从默认的 0.475 调到 0.25，第二片纸也会出现。更多模型和参数见[演示说明](docs/guides/demo.md)。

## 3. 在 GPU 上复现实验

**已有权重，想从照片重新推理**，请按[公开数据推理步骤](docs/guides/reproduce_extended.md#用已有权重重新推理)使用带权重的压缩包。可重跑 11 组基线与迁移、24 组扩展配置，并与报告逐项比较。

**需要重新训练**，请从包含 `CampusTACO/` 的源码仓库开始，按下面的步骤操作。

原实验使用 Python 3.10.19、PyTorch 2.5.1 + CUDA 12.1、Ultralytics 8.4.236 和一张 RTX 4060 Laptop GPU（8 GB）。下列命令使用已激活的虚拟环境，训练需要 CUDA。请先安装 `curl`、`sha256sum` 和 `bsdtar`（Ubuntu 包 `libarchive-tools`）。

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0").device)'
python tools/download_parallel.py
python tools/retrain.py --out runs/retrain
```

显卡自检应输出设备名和 `cuda:0`。如果自检失败，在同一个终端运行 `nvidia-smi`。使用 WSL 2 时还可运行 `ls -l /dev/dxg`。如果普通终端能运行自检，受限环境中看不到该设备，请在能访问显卡的终端激活同一个虚拟环境再运行实验。

- **TACO** 下载器按 [annotations.json](data/annotations.json) 获取 1,500 张原图，可重跑补齐。已有 `data/batch_*/` 全部原图，或根目录有 `TACO_01_of_06.zip` 至 `TACO_06_of_06.zip` 六个文件时，跳过下载命令。
- **HAIDA 和预训练权重** 脚本会下载并校验。也可事先放入 `data/HAIDA.zip`、`weights/yolo11n.pt` 和 `weights/yolo11s.pt`。详见[数据准备与分步运行](docs/guides/reproduce_extended.md)。
- **CampusTACO** [仓库内的 34 张照片、标注和掩膜](CampusTACO/README.md)已按批次固定用途。第 3 批 18 张用于开发和微调，前两批 16 张只用于测试。已有 E9 时，可跳过公开数据实验，单独运行 `python tools/retrain.py --e9 runs/extended/e9_high/weights/best.pt --out runs/local-fit`。

[重训脚本](tools/retrain.py)要求输出目录尚不存在。它在新目录内保存代码、划分、训练日志、权重和预测，并在校园最终微调前记录本次 E9 和开发集结果的校验值。重训数值会随硬件和训练过程变化。背景裁片补充实验需单独执行，见[校园复现步骤](docs/guides/campustaco_final.md#重新训练)。

完整重训后，比较 `runs/retrain/results/` 和仓库的 `results/`。下列命令使用新权重启动界面。

```bash
python runs/retrain/tools/app.py --campustaco --device 0
```

## 4. 对照报告查找结果

| 报告内容 | 数据与结果 |
| --- | --- |
| 数据划分、航拍瓶子迁移 | [固定划分](configs/splits/) · [HAIDA 来源与序列](results/final/campus_data.md) · [基线和迁移结果](results/final/comparison.csv) |
| TACO 分辨率、切片、P2、增强、联合训练、六类识别、FP16 | [实验对照表](results/extended/comparison.csv) · [三次续训](results/extended/seeds.json) · [配对区间](results/extended/paired.csv) · [中文分析](docs/guides/extended_results.md) |
| CampusTACO 两折开发和独立测试 | [开发集](results/campustaco_pilot/comparison.csv) · [固定方案](configs/campustaco_final.json) · [测试结果](results/campustaco_final/comparison.csv) · [逐图匹配](results/campustaco_final/per_image.csv) |
| 背景误报 | [16 个裁片](results/campustaco_background/comparison.csv) · [逐片记录](results/campustaco_background/per_crop.csv) |

在 TACO 的 206 张测试图上，E9 的三次高分辨率续训共享同一份 E8 父权重。使用 TTA 后，平均 AP50 为 **0.5020**，阈值 0.25 下小目标平均召回率为 **38.6%**。界面使用种子 42，阈值 0.475 由 197 张去重验证图选出，对应测试小目标召回率 27.0%、每图 0.73 个误报。

AP50 按完整分数排序计算。固定阈值下按 IoU ≥ 0.5 一对一匹配，待复核框数等于命中数加误报数。小目标按图像长边缩放至 640 后框面积小于 32² 像素定义。校园测试样本均含垃圾，背景裁片不能代表干净道路整图的误报率。

## 测试、报告和数据来源

```bash
python -m unittest discover -s tests -v
bash docs/final/build.sh
```

测试可在 CPU 上运行，缺少本地生成数据时会跳过对应检查。编译报告需要 latexmk、pdfLaTeX 和 PGF/TikZ，可直接使用已有图表，或上传 [Overleaf 源码包](docs/final/neurips-source.zip)，入口为 `main.tex`。

TACO 标注与类别映射取自 [TACO 上游版本 70479ad](https://github.com/pedropro/TACO/tree/70479ad9adc3da971a8ae75ac97eb1026910eec7)，保留[上游许可](licenses/TACO.txt)。航拍影像来自 [HAIDA](https://github.com/LiaoSteve/HAIDA-Trash-Dataset-High-Resolution-Aerial-image)。本校实拍数据未指定公开分发许可，使用前请阅读 [CampusTACO 数据说明](CampusTACO/README.md)。
