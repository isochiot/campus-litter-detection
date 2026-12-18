# CampusTACO 校园背景裁片

[结果解读](../../docs/guides/campustaco_final.md#校园背景误报测试) · [比较表](comparison.csv) · [逐片记录](per_crop.csv) · [裁片清单](regions.json)

本实验在原始整图测试完成后追加，使用同一批照片中的局部背景，保持四组权重和两个阈值固定。未改变原始照片、正样本标注、既有分组或整图评估结果。

## 数据与选区

- 开发组对应图像 1516–1533。18 个区域沿用第 3 批增强实验的[背景坐标](../../configs/splits/campustaco_ground.json)。每张只导出一次，未对开发组执行本次评估。
- 评估组对应图像 1500–1515。每张原图取一个背景区域。设短边为 S，评估窗口宽高为 S/2 和 3S/8，取最近整数。初始位置水平居中，底边距原图下边缘约 S/16。若和排除区冲突，先沿水平方向就近移动，必要时再上移。
- 排除区来自源标注和复核页。共 45 个默认目标和 6 个未确认候选。窗口与每个排除框至少在一个坐标轴上相隔短边的 5%。[解析器](../../tools/campustaco_exclusions.py)只解析复核页内嵌的 JSON，不执行页面脚本。
- 目检时调整了 000001、000005、000007 和 000015 的横向位置，避开前景纸袋、墙边三角形物体及草地和路面的可疑浅色碎片。保留自然落叶、标线、地砖纹理、设施和阴影。所有坐标均在裁片推理前确定。由于来源照片的整图结果此前已知，本轮是补充分析。
- `regions.json` 记录原图哈希、批次、窗口、排除框、裁片哈希、模型和阈值。窗口 `roi` 以原图左上角为坐标原点，记录 x、y、宽和高。每张 PNG 都与原图对应区域的解码像素逐通道比对。目检仍可能遗漏很小的垃圾。
- `predictions/*.npz` 为 16 个区域的推理结果，包含源图 ID 和候选框，框坐标相对裁片左上角。输入 1280，FP32，三尺度 TTA。预测分数达到阈值的有效框均计入背景误报。一片出现多个框时，触发片数只计一次。纯背景没有正样本，不计算检测 AP 或召回率。

## 离线查看和复算

本地裁片包 `runs/campustaco_background/CampusTACO-background.zip` 内附原始像素 PNG、空白 YOLO 标签、原图坐标清单、统计表和离线页面。解压后打开 `index.html` 可查看全部背景、切换模型及阈值、查看误报位置。与模型交付包分开保存，仅供本地项目使用。

项目根目录下用以下命令可只读核验预测及汇总。依赖沿用 `requirements-final.txt`。无本地原图时，最后一条命令跳过像素检查。

```bash
sha256sum -c results/campustaco_background/regions.sha256
python tools/background_campustaco.py check
python tests/test_campustaco_background.py
```

## 从原始文件重建

需有 CampusTACO v0.3 的源照片、`annotations.json`、`review.html` 和冻结配置。像素导出工具依赖 C++17、libjpeg 和 libpng 开发库。在有原始数据的完整工作区执行以下命令即可核对并导出裁片。已有同名图片时只校验，不改写。不同编解码库生成的 PNG 文件哈希可能不同。

```bash
mkdir -p .local/clean
c++ -O2 -std=c++17 tools/extract_campus_roi.cpp -lpng -ljpeg -o .local/clean/extract_campus_roi
python tools/background_campustaco.py prepare
python tools/background_campustaco.py package
```

只有全新实验副本缺少背景预测时才需要在 prepare 和 package 之间执行 `python tools/background_campustaco.py infer`。该步骤需要期末四组权重和 GPU，已存在的预测只做校验。附加测试不参与选权重、阈值调整或重新训练。
