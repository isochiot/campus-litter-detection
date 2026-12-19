# CampusTACO v0.3 独立测试归档

[结果与复现](../../docs/guides/campustaco_final.md) · [论文第 7–8 页](../../docs/final_report_revised.pdf#page=7) · [固定方案](../../configs/campustaco_final.json) · [开发阶段](../campustaco_pilot/README.md)

- `training/` 保存三个最终微调任务的训练配置、每轮损失、耗时、训练来源清单和权重哈希。训练只使用 ID 1516–1533。
- `ground_truth.json` 记录前两批 16 张图的原图尺寸、哈希和 22 个框。检测统一为类别 1，`source_category` 保留原始类别。
- `predictions/` 中每个 NPZ 含测试图 ID、原图坐标框、置信度、类别、逐图耗时和推理视图数。同名 JSON 对应权重和文件校验值。
- `comparison.csv` 和 `metrics.json` 将 12 组配置按两个阈值、整体和两批分别报告，共 72 行。AP50、AP 和时延与工作阈值无关，两行重复列出。时延以毫秒为单位。
- `per_image.csv` 逐图列出命中、漏检、小目标标注 ID 和误报。每张图有 12 组配置、两个阈值，共 384 条记录。
- `fp_overlap.csv` 以误报框和所有标注的最大 IoU 划分三个区间。distant 低于 0.1，partial 从 0.1 到小于 0.5，duplicate 至少为 0.5。见[配对图](paired.png)。

在项目根目录使用 `python tools/eval_campustaco_final.py --from-archive` 核验结果。此命令只读归档，不会重新运行模型或打开测试原图。
