"""Local photo review with the final YOLO checkpoints. Run python tools/app.py."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageDraw, ImageFont
from project_paths import RESULTS, ROOT

CONFIG = RESULTS / "final/app.json"
EXTENDED_CONFIG = RESULTS / "extended/app.json"
CAMPUS_WEIGHTS = ROOT / "runs/campustaco_final/repeat/weights/last.pt"
REVIEW = 0.50
LABELS = {
    "Litter": "垃圾",
    "Can or cup": "罐或杯",
    "Container accessory": "容器配件",
    "Plastic bag or wrapper": "塑料袋或包装",
    "Can": "罐",
    "Bottle": "瓶",
    "Bottle cap": "瓶盖",
    "Cup": "杯",
    "Lid": "盖子",
    "Plastic bag + wrapper": "塑料袋或包装",
    "Pop tab": "拉环",
    "Straw": "吸管",
    "Cigarette": "烟头",
    "Other": "其他",
}


@dataclass(frozen=True)
class Profile:
    weights: Path
    imgsz: int
    threshold: float
    bottle_only: bool = False
    augment: bool = False

    def __post_init__(self):
        if not 0.001 <= self.threshold <= 1:
            raise ValueError("置信度阈值必须在 0.001 到 1 之间。")
        if self.imgsz <= 0:
            raise ValueError("推理尺寸必须为正数。")


def profiles(config=CONFIG, *, campustaco=False, **overrides):
    settings = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    settings.update({key: value for key, value in overrides.items() if value is not None})
    size = settings.get("imgsz", 640)
    primary = ROOT / settings.get("weights", "runs/final/source/weights/best.pt")
    if not primary.is_file():
        raise FileNotFoundError(f"找不到单类权重 {primary}，请先训练模型或传入 --weights。")
    models = {
        "单类检测": Profile(
            primary,
            size,
            settings.get("threshold", 0.25),
            augment=settings.get("augment", False) and not overrides.get("weights"),
        )
    }
    for key, name, default in [("adapted", "航拍瓶子", "adapt"), ("classes", "十类识别", "ten")]:
        path = ROOT / (settings.get(key) or f"runs/final/{default}/weights/best.pt")
        if path.is_file():
            models[name] = Profile(
                path,
                settings.get(f"{key}_imgsz", 640),
                settings.get(f"{key}_threshold", 0.25),
                bottle_only=key == "adapted",
            )
        elif overrides.get(key):
            raise FileNotFoundError(path)
    if settings.get("broad"):
        path = ROOT / settings["broad"]
        if not path.is_file():
            raise FileNotFoundError(path)
        models["六类识别"] = Profile(path, settings["broad_imgsz"], settings["broad_threshold"])
    if campustaco:
        if not CAMPUS_WEIGHTS.is_file():
            raise FileNotFoundError(f"找不到本校微调权重 {CAMPUS_WEIGHTS}，请先完成 repeat 训练。")
        models["本校微调"] = Profile(CAMPUS_WEIGHTS, 1280, 0.475, augment=True)
    return models


@lru_cache(maxsize=3)
def load_model(path):
    from ultralytics import YOLO

    return YOLO(str(path))


def predict(image, profile, device):
    # Match predict_one(..., half=False): leaving quantize unset uses FP32 for .pt.
    result = load_model(profile.weights).predict(
        image,
        imgsz=profile.imgsz,
        device=device,
        conf=0.001,
        iou=0.7,
        rect=False,
        max_det=300,
        verbose=False,
        augment=profile.augment,
    )[0]
    return [
        ("Bottle" if profile.bottle_only else result.names[int(k)], score, (x1, y1, x2, y2))
        for x1, y1, x2, y2, score, k in result.boxes.data.cpu().tolist()
        if x2 > x1 and y2 > y1
    ]


def label_origin(box, size, canvas, occupied):
    """Try each edge before allowing a label to overlap another one."""
    x1, y1, x2, y2 = box
    w, h = size
    width, height = canvas
    for y in (y1 - h, y2, y1):
        for start in (x1, x2 - w):
            x = max(0, min(width - w, start))
            if 0 <= y <= height - h and all(
                x >= right or x + w <= left or y >= bottom or y + h <= top
                for left, top, right, bottom in occupied
            ):
                return x, y
    return max(0, min(width - w, x1)), max(0, min(height - h, y1 - h))


def annotate(image, detections, threshold):
    """Draw in upload coordinates. Keep scores unrounded through both decisions."""
    from matplotlib import get_data_path

    out = image.convert("RGB")
    out.info.clear()
    pen = ImageDraw.Draw(out)
    stroke = max(2, round(max(out.size) / 330))
    font = ImageFont.truetype(
        str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size=max(12, round(max(out.size) / 45))
    )
    occupied = []
    rows = []
    for label, score, coords in sorted(detections, key=lambda d: -d[1]):
        if score < threshold:
            continue
        x1, y1, x2, y2 = [round(x) for x in coords]
        index = len(rows) + 1
        review = score < REVIEW
        color = "#ffb335" if review else "#39edbc"
        pen.rectangle((x1, y1, x2, y2), outline="#112627", width=stroke + 1)
        pen.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        short = "Wrapper" if label == "Plastic bag + wrapper" else label
        text = f"{index}  {short}  {score:.2f}" + (" ?" if review else "")
        left, top, right, bottom = pen.textbbox((0, 0), text, font=font)
        w, h = right - left + 2 * stroke, bottom - top + 2 * stroke
        x, y = label_origin((x1, y1, x2, y2), (w, h), out.size, occupied)
        occupied.append((x, y, x + w, y + h))
        pen.rectangle((x, y, x + w, y + h), fill=color)
        pen.text((x + stroke - left, y + stroke - top), text, fill="#112627", font=font)
        rows.append(
            [
                index,
                LABELS.get(label, label),
                f"{score:.3f}",
                "需复核" if review else "较高分",
                f"({x1}, {y1}) – ({x2}, {y2})",
            ]
        )
    return out, rows


def summary(rows=None):
    if rows is None:
        return "上传现场照片，点击「检测照片」查看候选框。"
    if not rows:
        return "当前阈值下未检出候选框（0 个）。可降低阈值，并人工检查细小物体。"
    low = sum(row[3] == "需复核" for row in rows)
    return (
        f"<strong>共 {len(rows)} 个候选框</strong>"
        f'<span class="high">较高分 {len(rows) - low}</span>'
        f'<span class="low">需复核 {low}</span>'
    )


CSS = """
.gradio-container {max-width: min(1150px, 100vw) !important; margin: auto}
#heading {padding-block: 12px 5px}
#heading h1 {font-size: 26px; letter-spacing: .02em; margin: 0 0 5px}
#heading b {color: var(--primary-600); margin-right: 12px}
#heading p, #legend {color: var(--body-text-color-subdued)}
#stats {padding: 11px 15px; border-radius: 10px; background: var(--background-fill-secondary)}
#stats span {display: inline-block; margin-left: 24px}
#stats span:before {display:inline-block; content:""; width:10px; height:10px; margin-right:7px;
                    border-radius:50%; background:#109d83}
#stats .low:before {background: #e99a15}
@media (max-width: 600px) {
  #heading h1 {font-size: 20px}
  #heading b {display: block}
  #stats span {margin-left: 10px}
}
"""


def build_app(models, device):
    import gradio as gr

    def render(image, threshold, detections):
        if image is None or detections is None:
            return None, summary(), []
        marked, rows = annotate(image, detections, threshold)
        return marked, summary(rows), rows

    def detect(image, model, threshold):
        if image is None:
            raise gr.Error("请先上传一张现场照片。")
        boxes = predict(image, models[model], device)
        return *render(image, threshold, boxes), boxes

    def reset():
        return None, summary(), [], None

    first = next(iter(models))
    with gr.Blocks(
        title="CampusLitter · 校园垃圾检测", analytics_enabled=False, delete_cache=(900, 3600)
    ) as demo:
        gr.HTML(
            "<h1><b>CampusLitter</b>校园垃圾检测</h1><p>照片在本机处理。可下载标注图，按编号核对检测明细。</p>",
            elem_id="heading",
        )
        state = gr.State()
        with gr.Row():
            with gr.Column(scale=4, min_width=290):
                image = gr.Image(
                    label="现场照片",
                    sources=["upload"],
                    type="pil",
                    height=255,
                    placeholder="点击上传，或拖入一张照片",
                    buttons=[],
                )
                note = "航拍模型仅用瓶子标注微调。" if "航拍瓶子" in models else None
                model = gr.Radio(list(models), value=first, label="检测模型", interactive=True, info=note)
                threshold = gr.Slider(
                    0.001,
                    1,
                    value=models[first].threshold,
                    step=0.001,
                    label="最低置信度",
                    info="检测后拖动滑块筛选候选框。",
                )
                run = gr.Button("检测照片", variant="primary")
            with gr.Column(scale=7, min_width=290):
                marked = gr.Image(
                    label="检测结果",
                    format="png",
                    interactive=False,
                    height=420,
                    buttons=["fullscreen", "download"],
                    elem_id="result",
                )
                stats = gr.HTML(summary(), elem_id="stats")
                gr.Markdown(
                    "橙色问号标出置信度低于 0.50 的候选框。分数是模型输出，所有结果均需人工核对。",
                    elem_id="legend",
                )
        table = gr.Dataframe(
            headers=["编号", "预测类别", "置信度", "标记", "左上角 – 右下角（像素）"],
            label="检测明细",
            interactive=False,
            max_height=230,
            row_count=0,
            column_widths=[80, 168, 110, 110, 436],
            buttons=["copy"],
        )
        outputs = [marked, stats, table]
        # Serialize state updates so a slow prediction cannot overwrite a new upload.
        run.click(
            detect, [image, model, threshold], [*outputs, state], api_name="detect", concurrency_id="review"
        )
        events = {
            "api_visibility": "private",
            "concurrency_id": "review",
            "trigger_mode": "always_last",
            "show_progress": "hidden",
        }
        threshold.input(render, [image, threshold, state], outputs, **events)
        image.change(reset, outputs=[*outputs, state], **events)
        model.input(
            lambda name: (*reset(), models[name].threshold), model, [*outputs, state, threshold], **events
        )
    return demo


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="使用扩展实验的通用权重和六类模型")
    parser.add_argument("--campustaco", action="store_true", help="在扩展版中增加本校微调模型，默认仍为 E9")
    parser.add_argument("--weights", help="单类权重")
    parser.add_argument("--adapted", help="仅标注瓶子的航拍微调权重")
    parser.add_argument("--classes", help="十类权重")
    parser.add_argument("--imgsz", type=int, help="单类模型推理尺寸")
    parser.add_argument("--threshold", type=float, help="单类模型默认置信度阈值")
    parser.add_argument("--device", default=None, help="CPU 用 cpu，首张显卡用 0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    extended = args.extended or args.campustaco
    config = EXTENDED_CONFIG if extended else CONFIG
    if extended and not config.is_file():
        parser.error("缺少扩展实验配置，请先完成 E9、E15 的评估。")
    models = profiles(
        config,
        campustaco=args.campustaco,
        weights=args.weights,
        adapted=args.adapted,
        classes=args.classes,
        imgsz=args.imgsz,
        threshold=args.threshold,
    )
    return args, models


def main():
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    args, models = parse_options()
    import gradio as gr

    theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"])
    theme.set(body_text_color_subdued="*neutral_600", button_primary_background_fill="*primary_700")
    build_app(models, args.device).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        theme=theme,
        css=CSS,
        footer_links=[],
        max_file_size="32mb",
        run_history=False,
    )


if __name__ == "__main__":
    main()
