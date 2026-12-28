"""模型预测映射工具：导入模型 → 批量推理 → 把预测框（可选叠加真实标签）绘制到图片上。

与前端模块 `QT/modules/predict_map.py` 对应，逻辑保持一致（前端复用本文件的
`map_images()` 核心）。

依赖 ultralytics（模型推理）、cv2 / PIL（绘制）。

功能：
    - 递归收集图片，逐图用 ultralytics YOLO 推理，取预测框（分割模型取外接框）
    - 可选叠加真实标签（YOLO 检测框 / 分割多边形）做对比
    - 预测框绿色、真实标签红色；类别名可能为中文，绘制走 PIL + 中文字体
    - 输出保留 images_dir 的相对路径结构，中文路径用 imread_unicode / imwrite_unicode

用法:
    python tools/predict_map.py -m ./best.pt -i ./images -o ./vis
    python tools/predict_map.py -m ./best.pt -i ./images -o ./vis -l ./labels --conf 0.5

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、模型加载失败、推理/保存异常）
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断
"""

import argparse
import importlib.util
import sys
from pathlib import Path

# tools 目录（本文件所在目录）
TOOLS_DIR = Path(__file__).resolve().parent

_PREDICT_LABELS = None
_VISUALIZE = None


def _load_tools_module(name):
    """按文件名加载 tools 目录下的模块，避免顶层 import 导致缺依赖时崩溃。"""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_predict_labels():
    global _PREDICT_LABELS
    if _PREDICT_LABELS is None:
        _PREDICT_LABELS = _load_tools_module("predict_labels")
    return _PREDICT_LABELS


def _get_visualize():
    global _VISUALIZE
    if _VISUALIZE is None:
        _VISUALIZE = _load_tools_module("visualize")
    return _VISUALIZE


def _resolve_name(cls, source):
    """从 dict {cls: name} 或 list [name, ...] 解析类别名，回退 class_id 字符串。"""
    if isinstance(source, dict):
        return str(source.get(cls, cls))
    if isinstance(source, (list, tuple)) and 0 <= cls < len(source):
        return str(source[cls])
    return str(cls)


def _draw_map(img_bgr, boxes, pred_names, gt_items, gt_names, vis):
    """把预测框（绿）与真实标签（红）绘制到 BGR 图上，返回新 BGR 图。

    boxes    : [(cls, x1, y1, x2, y2, conf)]（像素坐标）
    gt_items : [(cls, kind, vals)]，kind 为 'detect' 或 'seg'（归一化坐标）
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    # 线宽与字号按图片大小自适应（与 visualize.draw_labels 一致）
    base = max(h, w)
    line_w = max(2, int(round(base / 640)))
    font_size = max(14, int(round(base / 48)))
    font = vis.load_font(font_size)

    # 预测框（绿色）
    for cls, x1, y1, x2, y2, conf in boxes:
        color = (0, 200, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        name = _resolve_name(cls, pred_names)
        text = f"{name} {conf:.2f}"
        label_pos = (x1, y1 - font_size - 4)
        bbox = draw.textbbox(label_pos, text, font=font)
        draw.rectangle(bbox, fill=(*color, 220))
        draw.text(label_pos, text, fill=(255, 255, 255), font=font)

    # 真实标签（红色）
    for cls, kind, vals in gt_items:
        color = (200, 0, 0)
        if kind == "detect":
            cx, cy, bw, bh = vals
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
            label_pos = (x1, y1 - font_size - 4)
        else:
            pts = []
            for i in range(0, len(vals), 2):
                pts.append((vals[i] * w, vals[i + 1] * h))
            if len(pts) >= 3:
                draw.polygon(pts, outline=color, width=line_w)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            label_pos = (min(xs), min(ys) - font_size - 4)

        name = _resolve_name(cls, gt_names)
        text = f"{name}(GT)"
        bbox = draw.textbbox(label_pos, text, font=font)
        draw.rectangle(bbox, fill=(*color, 220))
        draw.text(label_pos, text, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def map_images(model_path, images_dir, out_dir, conf=0.25, labels_dir="",
               stretch=False, log=print, progress=None):
    """核心：加载模型 → 逐图推理 → 绘制预测框（可选叠加真实标签）→ 写图。

    参数：
        model_path : 模型文件路径（.pt 等）
        images_dir : 图片目录
        out_dir    : 输出目录（保留 images_dir 相对路径结构）
        conf       : 置信度阈值
        labels_dir : 真实标签文件夹（可选，空字符串表示不叠加真实标签）
        stretch    : 直接拉伸到 320×320（适配非 letterbox 模型）
        log        : 日志回调 log(str)
        progress   : 进度回调 progress(当前, 总数)

    返回：{ok, fail, total, pred_detections, gt_items}
    """
    stats = {"ok": 0, "fail": 0, "total": 0,
             "pred_detections": 0, "gt_items": 0}

    pl = _get_predict_labels()
    vis = _get_visualize()

    model = pl.load_model(model_path)
    names = pl._names_to_dict(getattr(model, "names", {}))

    images_dir = Path(images_dir).expanduser()
    if not images_dir.is_dir():
        log(f"图片目录不存在：{images_dir}")
        return stats

    files = pl.find_images(images_dir)
    if not files:
        log("图片目录中没有找到图片。")
        return stats

    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = Path(labels_dir).expanduser() if labels_dir else None

    # 真实标签类别名：优先 labels_dir 同级 classes.txt，回退 model.names
    gt_names = names
    if labels is not None:
        gt_names = vis.load_class_names(labels) or names

    log(f"加载模型：{model_path}")
    log(f"图片 {len(files)} 张，置信度 {conf}")
    if stretch:
        log("已开启直接拉伸预处理（imgsz=320，适配非 letterbox 模型）。")
    if labels is not None:
        log(f"真实标签目录：{labels}")
    else:
        log("未指定真实标签目录，仅绘制预测框。")

    total = len(files)
    stats["total"] = total
    for i, img_path in enumerate(files):
        if progress:
            progress(i + 1, total)
        rel = img_path.relative_to(images_dir)

        try:
            if stretch:
                result = pl.predict_stretch(model, str(img_path), conf=conf)
            else:
                result = model(str(img_path), conf=conf, verbose=False)[0]
        except Exception as exc:  # noqa: BLE001
            stats["fail"] += 1
            log(f"[失败] {rel}：{exc}")
            continue

        boxes = pl.result_to_boxes(result)
        stats["pred_detections"] += len(boxes)

        gt_items = []
        if labels is not None:
            lbl = labels / rel.with_suffix(".txt")
            if lbl.is_file():
                gt_items = vis.parse_label_file(lbl)
        stats["gt_items"] += len(gt_items)

        img = vis.imread_unicode(img_path)
        if img is None:
            stats["fail"] += 1
            log(f"[失败] 无法读取 {rel}")
            continue

        annotated = _draw_map(img, boxes, names, gt_items, gt_names, vis)

        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not vis.imwrite_unicode(dst, annotated):
            stats["fail"] += 1
            log(f"[失败] 保存失败 {dst}")
            continue

        stats["ok"] += 1
        log(f"[{i + 1}/{total}] {rel}（预测 {len(boxes)} 框 / 真实 {len(gt_items)} 标签）")

    log(f"\n完成：处理 {stats['ok']} 张，失败 {stats['fail']} 张，"
        f"共 {stats['pred_detections']} 个预测框 / {stats['gt_items']} 个真实标签。")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="模型预测映射：把预测结果绘制到图片上")
    parser.add_argument("--model", "-m", required=True, help="模型文件路径（.pt 等）")
    parser.add_argument("--images", "-i", required=True, help="图片目录")
    parser.add_argument("--out", "-o", required=True, help="输出目录")
    parser.add_argument("--conf", "-c", type=float, default=0.25,
                        help="置信度阈值，默认 0.25")
    parser.add_argument("--labels", "-l", default="",
                        help="真实标签文件夹（可选，留空则不叠加真实标签）")
    parser.add_argument("--stretch", action="store_true", default=False,
                        help="直接拉伸到 320×320（适配非 letterbox 模型）")
    args = parser.parse_args()

    def log(msg):
        print(msg, flush=True)

    try:
        stats = map_images(
            model_path=args.model,
            images_dir=args.images,
            out_dir=args.out,
            conf=args.conf,
            labels_dir=args.labels,
            stretch=args.stretch,
            log=log,
        )
    except KeyboardInterrupt:
        print("\n[中断] 用户取消。", file=sys.stderr)
        sys.exit(130)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 预测映射失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
