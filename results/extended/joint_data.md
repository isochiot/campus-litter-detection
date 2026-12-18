# E14 联合训练与 E15 六类标注

在已有 `data/e5_1`、`data/e5_10` 和 `data/campus` 的仓库根目录运行以下命令。准备脚本不下载数据，不覆盖已有输出。图片优先使用硬链接，标签文件独立生成。

```bash
python tools/prepare_joint.py
python -m unittest discover -s tests -p test_joint.py -v
```

## E14 联合训练

`data/ext_joint/data.yaml` 使用单类 `Litter`。训练集由 1,095 张 TACO 照片（3,450 框）与 75 帧 [HAIDA 校园训练数据](../final/campus_data.md)（444 个瓶子框）组成，共 1,170 张、3,894 框。每张图只加入一次，校园样本占图像的 6.4%、框的 11.4%。为避免同号图像冲突，混合训练集中的校园文件置于 `haida/`，图像 ID 加 10,000，标注 ID 接续 TACO 的序号。

选取检查点使用原 TACO 验证集 199 张、690 框，混合目录中的测试集为 TACO 206 张、644 框。两域分别使用原 `e5_1` 和 `campus` 的验证集与测试集评分。HAIDA 的 27 帧验证、132 帧测试均未加入联合训练。

## E15 六类训练

`data/e5_broad/data.yaml` 保留 [TACO 固定划分](../../configs/splits/full.json)及原图像、标注 ID、顺序和框坐标。下表的类别编号用于 YOLO，COCO 编号加一。[机器可读映射和计数](joint_data.json)可与原十类标注核对。

| 编号 | 类别 | 原十类成员 | 训练框 | 验证框 | 测试框 |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | Bottle | Bottle | 312 | 58 | 69 |
| 1 | Can or cup | Can, Cup | 338 | 61 | 66 |
| 2 | Container accessory | Bottle cap, Lid, Pop tab, Straw | 455 | 80 | 101 |
| 3 | Plastic bag or wrapper | Plastic bag + wrapper | 630 | 119 | 101 |
| 4 | Cigarette | Cigarette | 491 | 100 | 76 |
| 5 | Other | Other | 1,224 | 272 | 231 |
| 合计 | | | 3,450 | 690 | 644 |

保留瓶子、烟头和包装类便于追踪专项表现，合并罐子和杯子、容器配件可增加训练样本较少的类别所共享的标注。六类和十类宏平均 AP 的类别要求不同。要判断定位能力是否变化，应另将两套预测和真值统一到相同类别空间评分。

两项实验均保留原 TACO 验证集用于训练时的检查点选择。按现有 `final_metrics.load_case` 协议，使用 `e5_1` 或 `e5_broad` 评分时会剔除验证集中与训练场景近重复的 ID 1084 和 1157，阈值选择使用余下 197 张图。测试集保持不变。
