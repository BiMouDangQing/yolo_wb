"""模型预测标注工具：导入一个模型，对图片批量推理，自动生成标签。

与前端模块 `QT/modules/predict_labels.py` 对应，逻辑保持一致（前端复用本文件的
`convert()` 核心）。

依赖 ultralytics（模型推理）。

支持：
    - 导入 YOLO 模型（检测 detect / 分割 segment，.pt 等）批量推理
    - 输出格式：YOLO（检测框 / 分割多边形）、COCO（检测框 / 含分割）
    - 开关「分割模型输出检测框」：即使导入的是分割模型，也把预测结果转成
      目标检测框标签（取分割 mask 的外接矩形），而非多边形
    - 目标类别过滤：只预测/输出指定类别（编号或名称），留空=全部类别

用法:
    # YOLO 检测框输出
    python tools/predict_labels.py -m ./best.pt -i ./images -o ./labels --format yolo

    # YOLO 分割多边形输出（分割模型）
    python tools/predict_labels.py -m ./best-seg.pt -i ./images -o ./labels --format yolo-seg

    # 分割模型但输出检测框（开关 --seg-as-detect）
    python tools/predict_labels.py -m ./best-seg.pt -i ./images -o ./labels --format yolo --seg-as-detect

    # COCO 输出（含分割）
    python tools/predict_labels.py -m ./best-seg.pt -i ./images -o ./coco --format coco

    # 只输出指定类别（编号或名称，留空=全部类别）
    python tools/predict_labels.py -m ./best.pt -i ./images -o ./labels --class 0

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、模型加载失败、推理异常）
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断
"""

import argparse
import json
import sys
from pathlib import Path

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# ==================== 配置区（直接在这里修改） ====================
MODEL_PATH = ""     # 模型文件路径（.pt 等）
IMAGES_DIR = ""     # 图片目录
OUT_DIR = ""        # 标签输出目录
FORMAT = "yolo"     # yolo / yolo-seg / coco
CONF = 0.25         # 置信度阈值
SEG_AS_DETECT = False  # 分割模型输出检测框（开关）
STRETCH = False        # 直接拉伸到 320×320（适配非 letterbox 模型）
TARGET_CLASS = ""      # 目标类别编号或名称（空字符串 = 全部类别）
# ================================================================


def load_model(model_path):
    """加载 ultralytics YOLO 模型。"""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"缺少 ultralytics 依赖：{exc}") from exc
    return YOLO(model_path)


def predict_stretch(model, img_path, conf=0.25, imgsz=320):
    """用「直接拉伸到 imgsz×imgsz」的方式推理，返回 result 对象。

    适配按固定尺寸直接 resize（非 letterbox）训练的模型（如 RKNN 重导出的 ONNX）。
    通过临时 monkeypatch LetterBox 令 scale_fill=True，并在调用时显式传 imgsz。
    imgsz 固定 320（该模型输入尺寸）。
    """
    import ultralytics.data.augment as A
    orig_init = A.LetterBox.__init__

    def patched(self, *a, **kw):
        kw.setdefault("scale_fill", True)
        orig_init(self, *a, **kw)

    A.LetterBox.__init__ = patched
    try:
        return model(str(img_path), conf=conf, imgsz=imgsz, verbose=False)[0]
    finally:
        A.LetterBox.__init__ = orig_init


def model_is_seg(model):
    """判断模型是否为分割模型（依据 ultralytics 的 task 字段）。"""
    task = getattr(model, "task", "detect")
    return task in ("segment", "seg")


def _names_to_dict(names):
    """把 model.names 规范成 {class_id: name} 字典。"""
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def _keep_target(items, names, target_class):
    """按目标类别过滤 items（首元素为 class id，boxes / polys 通用）。

    target_class 为空字符串 / None 时不过滤，原样返回；
    纯数字字符串按 class id 匹配（int(target_class)）；
    其余按类别名在 names 中反查 class id，查不到返回空列表（该图无该类别框）。
    匹配语义与 predict_filter.py 的 _max_confidence 保持一致。
    """
    if target_class is None or target_class == "":
        return items
    if target_class.isdigit():
        class_id = int(target_class)
    else:
        class_id = next((k for k, v in names.items() if v == target_class), None)
        if class_id is None:
            return []
    return [item for item in items if item[0] == class_id]


def result_to_boxes(result):
    """从检测结果提取框列表 [(cls, x1, y1, x2, y2, conf)]（像素坐标）。

    分割模型也总有 boxes（mask 对应的外接框由 ultralytics 一并给出），
    但这里取 boxes 原始值；若调用方要「分割 mask 的精确外接框」，用
    polygons_to_boxes() 更准确。
    """
    out = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy
    conf = boxes.conf
    cls = boxes.cls
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i].tolist())
        out.append((int(cls[i]), x1, y1, x2, y2, float(conf[i])))
    return out


def result_to_polygons(result):
    """从分割结果提取多边形列表 [(cls, [x1,y1,x2,y2,...], conf)]（像素坐标）。

    无 masks（检测模型或该图无目标）时返回空列表。
    """
    out = []
    masks = getattr(result, "masks", None)
    if masks is None:
        return out
    xy_list = getattr(masks, "xy", None)
    if not xy_list:
        return out
    cls_list = result.boxes.cls.tolist() if result.boxes is not None else []
    conf_list = result.boxes.conf.tolist() if result.boxes is not None else []
    for i, pts in enumerate(xy_list):
        flat = []
        for p in pts:
            flat.extend((float(p[0]), float(p[1])))
        cls = int(cls_list[i]) if i < len(cls_list) else 0
        conf = float(conf_list[i]) if i < len(conf_list) else 0.0
        out.append((cls, flat, conf))
    return out


def polygons_to_boxes(polys):
    """把多边形列表转成检测框列表 [(cls, x1, y1, x2, y2, conf)]（取外接矩形）。"""
    out = []
    for cls, pts, conf in polys:
        xs = pts[0::2]
        ys = pts[1::2]
        if not xs:
            continue
        out.append((cls, min(xs), min(ys), max(xs), max(ys), conf))
    return out


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def write_yolo_detect(path, boxes, w, h):
    """写 YOLO 检测框标签：每行 class cx cy bw bh（归一化）。"""
    lines = []
    for cls, x1, y1, x2, y2, _conf in boxes:
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        cx = _clamp(cx, 0.0, 1.0)
        cy = _clamp(cy, 0.0, 1.0)
        bw = _clamp(bw, 0.0, 1.0)
        bh = _clamp(bh, 0.0, 1.0)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_yolo_seg(path, polys, w, h):
    """写 YOLO 分割多边形标签：每行 class x1 y1 x2 y2 ...（归一化）。"""
    lines = []
    for cls, pts, _conf in polys:
        norm = []
        for i in range(0, len(pts), 2):
            norm.append(f"{_clamp(pts[i] / w, 0.0, 1.0):.6f}")
            norm.append(f"{_clamp(pts[i + 1] / h, 0.0, 1.0):.6f}")
        lines.append(" ".join([str(cls)] + norm))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_coco(coco_path, records, names, seg_mode):
    """写 COCO 格式 JSON。records 为 [(rel_name, w, h, boxes_or_polys), ...]。

    seg_mode=True 时 records 里是 polygons（含 segmentation 字段），
    否则是 boxes（只写 bbox）。category_id 用 1-based 的 class_id+1。
    """
    images = []
    annotations = []
    categories = []

    for cid, name in sorted(names.items()):
        categories.append({"id": cid + 1, "name": name, "supercategory": "none"})

    img_id = 1
    ann_id = 1
    for rel_name, w, h, items in records:
        images.append({
            "id": img_id, "file_name": rel_name, "width": int(w), "height": int(h),
        })
        for item in items:
            if seg_mode:
                cls, pts, conf = item
                xs = pts[0::2]
                ys = pts[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                bbox = [x1, y1, x2 - x1, y2 - y1]
                area = float((x2 - x1) * (y2 - y1))
                seg = [[round(v, 2) for v in pts]]
                ann = {
                    "id": ann_id, "image_id": img_id, "category_id": cls + 1,
                    "bbox": [round(v, 2) for v in bbox], "area": round(area, 2),
                    "iscrowd": 0, "segmentation": seg, "score": round(conf, 4),
                }
            else:
                cls, x1, y1, x2, y2, conf = item
                bbox = [x1, y1, x2 - x1, y2 - y1]
                area = float((x2 - x1) * (y2 - y1))
                ann = {
                    "id": ann_id, "image_id": img_id, "category_id": cls + 1,
                    "bbox": [round(v, 2) for v in bbox], "area": round(area, 2),
                    "iscrowd": 0, "score": round(conf, 4),
                }
            annotations.append(ann)
            ann_id += 1
        img_id += 1

    doc = {"images": images, "annotations": annotations, "categories": categories}
    coco_path.parent.mkdir(parents=True, exist_ok=True)
    coco_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def find_images(images_dir):
    """递归收集图片，返回排序后的列表。"""
    images_dir = Path(images_dir).expanduser()
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    )


def convert(model_path, images_dir, out_dir, fmt="yolo", conf=0.25,
            seg_as_detect=False, stretch=False, target_class="",
            log=print, progress=None):
    """核心：加载模型 → 逐图推理 → 写标签。返回统计 dict。

    参数：
        model_path    : 模型文件路径（.pt 等）
        images_dir    : 图片目录
        out_dir       : 标签输出目录
        fmt           : yolo / yolo-seg / coco
        conf          : 置信度阈值
        seg_as_detect : 分割模型输出检测框（开关）
        stretch       : 直接拉伸到 320×320（适配非 letterbox 模型）
        target_class  : 目标类别编号或名称（空字符串 = 全部类别）
        log           : 日志回调 log(str)
        progress      : 进度回调 progress(当前, 总数)

    返回：{ok, fail, total, detections, seg, is_seg_model, coco_path}
    """
    stats = {"ok": 0, "fail": 0, "total": 0, "detections": 0, "seg": 0,
             "is_seg_model": False, "coco_path": None}

    model = load_model(model_path)
    names = _names_to_dict(getattr(model, "names", {}))
    is_seg = model_is_seg(model)
    stats["is_seg_model"] = is_seg

    images_dir = Path(images_dir).expanduser()
    if not images_dir.is_dir():
        log(f"图片目录不存在：{images_dir}")
        return stats

    files = find_images(images_dir)
    if not files:
        log("图片目录中没有找到图片。")
        return stats

    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    task_desc = "分割" if is_seg else "检测"
    log(f"加载模型：{model_path}（{task_desc}模型）")
    log(f"图片 {len(files)} 张，输出格式 {fmt}，置信度 {conf}")
    if target_class:
        log(f"目标类别：{target_class}")
    else:
        log("目标类别：全部类别")
    if stretch:
        log("已开启直接拉伸预处理（imgsz=320，适配非 letterbox 模型）。")
    if is_seg and seg_as_detect:
        log("已开启「分割模型输出检测框」：分割结果将转为外接矩形检测框。")

    # 是否写 COCO
    is_coco = fmt == "coco"
    # 是否输出分割多边形（YOLO-seg，或 COCO 时也带 segmentation）
    # 注意：本工具 fmt 里 yolo-seg 才输出多边形；coco 视 seg_as_detect 决定是否带 segmentation
    write_seg = False
    if is_seg and not seg_as_detect:
        if fmt == "yolo-seg":
            write_seg = True
        elif fmt == "coco":
            write_seg = True  # COCO 默认带上分割
        # fmt == "yolo" 时也允许分割模型输出多边形？不：yolo 明确表示检测框。
        # 用户想输出多边形时应选 yolo-seg。

    coco_records = []
    total = len(files)
    for i, img_path in enumerate(files):
        if progress:
            progress(i + 1, total)
        rel_name = img_path.name

        try:
            if stretch:
                result = predict_stretch(model, str(img_path), conf=conf)
            else:
                result = model(str(img_path), conf=conf, verbose=False)[0]
        except Exception as exc:  # noqa: BLE001
            stats["fail"] += 1
            log(f"[失败] {img_path.name}：{exc}")
            continue

        h, w = result.orig_shape[:2]

        boxes = []
        polys = []
        if is_seg:
            polys = result_to_polygons(result)
            if seg_as_detect:
                boxes = polygons_to_boxes(polys)
            elif write_seg:
                pass  # 直接用 polys
            else:
                # fmt == "yolo"（用户明确要检测框）→ 用 boxes 原始外接框
                boxes = result_to_boxes(result)
        else:
            boxes = result_to_boxes(result)

        if target_class:
            boxes = _keep_target(boxes, names, target_class)
            polys = _keep_target(polys, names, target_class)

        if is_coco:
            if write_seg:
                coco_records.append((rel_name, w, h, polys))
                stats["seg"] += len(polys)
            else:
                coco_records.append((rel_name, w, h, boxes))
                stats["detections"] += len(boxes)
            stats["ok"] += 1
        else:
            out_txt = out_dir / (img_path.stem + ".txt")
            if write_seg:
                write_yolo_seg(out_txt, polys, w, h)
                stats["seg"] += len(polys)
            else:
                write_yolo_detect(out_txt, boxes, w, h)
                stats["detections"] += len(boxes)
            stats["ok"] += 1

    if is_coco:
        coco_path = out_dir / "_annotations.coco.json"
        write_coco(coco_path, coco_records, names, write_seg)
        stats["coco_path"] = str(coco_path)
        log(f"COCO 标注已生成：{coco_path}")

    # 写类别映射（YOLO 场景便于复用 classes.txt）
    if names:
        classes_out = out_dir / "classes.txt"
        classes_out.write_text(
            "\n".join(name for _, name in sorted(names.items())) + "\n",
            encoding="utf-8",
        )

    log(f"\n完成：处理 {stats['ok']} 张，失败 {stats['fail']} 张，"
        f"共 {stats['detections']} 个检测框 / {stats['seg']} 个分割。")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="模型预测标注：导入模型对图片推理生成标签")
    parser.add_argument("--model", "-m", default=MODEL_PATH, help="模型文件路径（.pt 等）")
    parser.add_argument("--images", "-i", default=IMAGES_DIR, help="图片目录")
    parser.add_argument("--out", "-o", default=OUT_DIR, help="标签输出目录")
    parser.add_argument("--format", "-f", default=FORMAT,
                        choices=["yolo", "yolo-seg", "coco"],
                        help="输出格式：yolo=检测框，yolo-seg=分割多边形，coco=COCO JSON")
    parser.add_argument("--conf", "-c", type=float, default=CONF, help="置信度阈值，默认 0.25")
    parser.add_argument("--seg-as-detect", action="store_true", default=SEG_AS_DETECT,
                        help="分割模型输出检测框（取 mask 外接矩形）")
    parser.add_argument("--stretch", action="store_true", default=STRETCH,
                        help="直接拉伸到 320×320（适配非 letterbox 模型）")
    parser.add_argument("--class", dest="target_class", default=TARGET_CLASS,
                        help="目标类别编号或名称，留空=全部类别")
    args = parser.parse_args()

    if not args.model:
        parser.error("请用 --model 指定模型文件。")
    if not args.images:
        parser.error("请用 --images 指定图片目录。")
    if not args.out:
        parser.error("请用 --out 指定标签输出目录。")

    def log(msg):
        print(msg, flush=True)

    try:
        stats = convert(
            model_path=args.model,
            images_dir=args.images,
            out_dir=args.out,
            fmt=args.format,
            conf=args.conf,
            seg_as_detect=args.seg_as_detect,
            stretch=args.stretch,
            target_class=args.target_class,
            log=log,
        )
    except KeyboardInterrupt:
        print("\n[中断] 用户取消。", file=sys.stderr)
        sys.exit(130)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 预测标注失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
