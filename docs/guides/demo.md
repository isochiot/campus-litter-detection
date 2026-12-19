# 在本机复核校园照片

按 [README](../../README.md) 准备 Python 3.10 和模型权重。从项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python tools/app.py --campustaco --device cpu
```

浏览器打开 [本机界面](http://127.0.0.1:7860)。使用首张显卡时改为 `--device 0`。端口被占用时可加 `--port 7861`。界面只监听本机地址，Gradio 会临时缓存上传图和结果图。仅有 E9 时去掉 `--campustaco`。

## 对照报告里的两片纸

1. 上传 [000004.jpg](../../CampusTACO/campus_01/000004.jpg)，或选一张不超过 32 MB 的现场照片。选择「单类检测」，点击「检测照片」。
2. 切换到「本校微调」，重新检测。原实验的 Repeat 在默认阈值 0.475 下只显示一片纸。拖动滑块到 0.25，第二片纸也会被标出。滑块筛选已缓存的预测，换图或切换模型才需要重新推理。
3. 按图中编号核对表格中的原始分数和像素坐标。低于 0.50 的框带橙色问号。同一物体可能对应多个框，模型分数也未经概率校准。复核后可下载带标注的 PNG。

## 模型与参数

界面读取 [app.json](../../results/extended/app.json)。通用检测使用种子 42 的 E9，校园模式使用预先选定的 Repeat。两者在报告中均使用 1280 输入、FP32 和三尺度测试时增强。六类、十类和航拍模型只在相应权重存在时显示。

| 模式 | 归档默认阈值 | 权重 |
| --- | ---: | --- |
| 单类检测 | 0.475 | `runs/extended/e9_high/weights/best.pt` |
| 本校微调 | 0.475 | `runs/campustaco_final/repeat/weights/last.pt` |
| 六类识别 | 0.30 | `runs/extended/e15_broad/weights/best.pt` |
| 十类识别 | 0.30 | `runs/final/ten/weights/best.pt` |
| 航拍瓶子 | 0.55 | `runs/final/adapt_high/weights/best.pt` |

命令行的 `--weights`、`--imgsz`、`--threshold` 只覆盖通用单类模式。手动指定 `--weights` 会关闭该模式的 TTA。航拍模型只用瓶子标注做过微调。若已生成 TACO 数据集，可用六类模式查看 `data/e5_1/images/val/batch_12/000046.jpg`，对应报告中验证图 347 的重叠框案例。

## 整理带权重项目包

在保存了报告原始权重与训练日志的工作区，运行 `python tools/package_campustaco_final.py --output runs/release`。脚本根据预测记录核验模型哈希，在该目录生成 `CampusLitter-final.zip` 和 `neurips-source.zip`，并回读校验每个文件。项目包可用于离线复算和演示，不包含校园原图、掩膜、公开数据原图或虚拟环境。重新训练需要仓库中的源数据。新训练权重与报告归档的校验值通常不同，应在各自的输出目录使用。
