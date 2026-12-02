"""YOLO ↔ COCO 标签格式互转工具。

与前端模块 `QT/modules/yolo_coco.py` 对应，逻辑保持一致（前端复用本文件的
`convert()` 核心）。

支持：
    - yolo → coco：扫描 images 与 labels，把每张图的 YOLO txt（自动识别检测框 /
      分割多边形）合并成一个 COCO JSON，并生成 classes.txt
    - coco → yolo：读取 COCO JSON，按 images[].file_name 逐张写出 YOLO txt，
      并生成 classes.txt

YOLO 检测框：每行 `class cx cy w h`（归一化）
YOLO 分割：  每行 `class x1 y1 x2 y2 ...`（归一化，顶点偶数个）
COCO 检测框：annotations[].bbox = [x, y, w, h]（像素，xywh）
COCO 分割：  annotations[].segmentation = [[x1,y1,x2,y2,...]]（像素多边形）

用法:
    # YOLO -> COCO（labels 与 images 同名）
    python tools/yolo_coco.py -i ./images -l ./labels -o ./coco.json --mode yolo2coco

    # COCO -> YOLO
    python tools/yolo_coco.py -c ./annotations.json -o ./labels --mode coco2yolo

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、解析失败）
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


def read_image_size(path):
    """读取图片显示尺寸 (width, height)；按 EXIF 方向旋转后再取。"""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def find_images(images_dir):
    """递归收集图片，返回 {stem: path}。"""
    images_dir = Path(images_dir).expanduser()
    if not images_dir.is_dir():
        return {}
    return {
        p.stem: p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    }


def parse_yolo_line(line):
    """解析单行 YOLO，返回 (cls, kind, values) 或 None。

    kind: 'detect'（cx cy w h，归一化）或 'seg'（顶点列表，归一化）。
    """
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(parts[0])
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    if len(vals) == 4:
        return (cls, "detect", vals)
    if len(vals) >= 6 and len(vals) % 2 == 0:
        return (cls, "seg", vals)
    return None


def parse_yolo_file(path):
    """解析 YOLO txt，返回 (detect_items, seg_items)。

    detect_items: [(cls, cx, cy, w, h)]（归一化）
    seg_items:    [(cls, [x1,y1,x2,y2,...])]（归一化）
    """
    detect = []
    seg = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            parsed = parse_yolo_line(line)
            if parsed is None:
                continue
            cls, kind, vals = parsed
            if kind == "detect":
                detect.append((cls, vals[0], vals[1], vals[2], vals[3]))
            else:
                seg.append((cls, vals))
    except OSError:
        pass
    return detect, seg


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def load_classes(labels_dir):
    """从 labels 目录（或其上级）读 classes.txt，返回 [name, ...]。"""
    d = Path(labels_dir).expanduser()
    for _ in range(3):
        p = d / "classes.txt"
        if p.is_file():
            try:
                return [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            except OSError:
                return []
        if d.parent == d:
            break
        d = d.parent
    return []


def _class_names(labels_dir):
    """读取 classes.txt，返回 [name, ...]（行号即 class_id）。"""
    return load_classes(labels_dir)


def _name_for(names, cls):
    """取 class_id 对应的类别名；classes.txt 覆盖则用名字，否则用数字。"""
    if 0 <= cls < len(names) and names[cls]:
        return names[cls]
    return str(cls)


def yolo_to_coco(images_dir, labels_dir, coco_path, log=print, progress=None):
    """把 YOLO 标签合并为一个 COCO JSON。返回统计 dict。"""
    stats = {"ok": 0, "fail": 0, "images": 0, "annotations": 0,
             "seg_annotations": 0, "coco_path": str(coco_path)}

    images = find_images(images_dir)
    if not images:
        log(f"images 目录中没有找到图片：{images_dir}")
        return stats

    labels_dir = Path(labels_dir).expanduser()
    coco_path = Path(coco_path).expanduser()

    images_out = []
    annotations = []
    # YOLO class_id（稀疏）-> COCO category_id（连续 1-based）
    class_to_cat = {}
    cat_to_class = {}

    def cat_id_for(cls):
        if cls not in class_to_cat:
            cat_id = len(class_to_cat) + 1
            class_to_cat[cls] = cat_id
            cat_to_class[cat_id] = cls
        return class_to_cat[cls]

    names = _class_names(labels_dir)

    total = len(images)
    for idx, (stem, img_path) in enumerate(sorted(images.items())):
        if progress:
            progress(idx + 1, total)
        label_path = labels_dir / (stem + ".txt")
        detect, seg = parse_yolo_file(label_path) if label_path.is_file() else ([], [])

        try:
            w, h = read_image_size(img_path)
        except Exception as exc:  # noqa: BLE001
            stats["fail"] += 1
            log(f"[失败] 无法读取图片尺寸 {img_path.name}：{exc}")
            continue

        image_id = len(images_out) + 1
        images_out.append({
            "id": image_id,
            "file_name": img_path.name,
            "width": int(w),
            "height": int(h),
        })

        # 检测框
        for cls, cx, cy, bw, bh in detect:
            x1 = _clamp(cx - bw / 2.0, 0.0, 1.0) * w
            y1 = _clamp(cy - bh / 2.0, 0.0, 1.0) * h
            x2 = _clamp(cx + bw / 2.0, 0.0, 1.0) * w
            y2 = _clamp(cy + bh / 2.0, 0.0, 1.0) * h
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": cat_id_for(cls),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
            })
        # 分割多边形
        for cls, vals in seg:
            pts = []
            for i in range(0, len(vals), 2):
                pts.append(_clamp(vals[i], 0.0, 1.0) * w)
                pts.append(_clamp(vals[i + 1], 0.0, 1.0) * h)
            xs = pts[0::2]
            ys = pts[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": cat_id_for(cls),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
                "segmentation": [[round(v, 2) for v in pts]],
            })
        stats["ok"] += 1

    categories = [
        {"id": cat_id, "name": _name_for(names, cat_to_class[cat_id]),
         "supercategory": "none"}
        for cat_id in sorted(cat_to_class)
    ]

    doc = {"images": images_out, "annotations": annotations, "categories": categories}
    coco_path.parent.mkdir(parents=True, exist_ok=True)
    coco_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    stats["images"] = len(images_out)
    stats["annotations"] = len(annotations)
    stats["seg_annotations"] = sum(1 for a in annotations if "segmentation" in a)
    return stats


def coco_to_yolo(coco_path, labels_dir, log=print, progress=None):
    """把 COCO JSON 展开为每图一个 YOLO txt，并生成 classes.txt。返回统计 dict。"""
    stats = {"ok": 0, "fail": 0, "images": 0, "annotations": 0,
             "seg_annotations": 0, "labels_dir": str(labels_dir)}

    coco_path = Path(coco_path).expanduser()
    if not coco_path.is_file():
        log(f"COCO 文件不存在：{coco_path}")
        return stats

    try:
        doc = json.loads(coco_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        log(f"COCO 解析失败：{exc}")
        stats["fail"] += 1
        return stats

    labels_dir = Path(labels_dir).expanduser()
    labels_dir.mkdir(parents=True, exist_ok=True)

    images = doc.get("images") or []
    annotations = doc.get("annotations") or []
    categories = doc.get("categories") or []

    # image_id -> {width, height, file_name}
    img_map = {}
    for im in images:
        img_map[int(im["id"])] = {
            "file_name": im.get("file_name") or f"{im['id']}",
            "width": float(im.get("width", 0)),
            "height": float(im.get("height", 0)),
        }

    # category_id(1-based) -> class_id(0-based)
    cat_map = {}
    for cat in categories:
        cat_map[int(cat["id"])] = int(cat["id"]) - 1

    # 按 image_id 分组 annotation
    ann_by_image = {}
    for ann in annotations:
        img_id = int(ann["image_id"])
        ann_by_image.setdefault(img_id, []).append(ann)

    total = len(images)
    for idx, im in enumerate(images):
        if progress:
            progress(idx + 1, total)
        img_id = int(im["id"])
        info = img_map.get(img_id)
        if info is None:
            stats["fail"] += 1
            log(f"[失败] image_id={img_id} 缺少 image 记录")
            continue
        w = info["width"]
        h = info["height"]
        file_name = info["file_name"]
        stem = Path(file_name).stem

        lines = []
        for ann in ann_by_image.get(img_id, []):
            cat_id = int(ann["category_id"])
            cls = cat_map.get(cat_id, cat_id - 1)
            bbox = ann.get("bbox")
            seg = ann.get("segmentation")
            stats["annotations"] += 1
            if seg:
                # 取第一段多边形
                poly = seg[0] if isinstance(seg, list) and seg else []
                if len(poly) >= 6 and len(poly) % 2 == 0:
                    norm = []
                    for i in range(0, len(poly), 2):
                        norm.append(f"{_clamp(poly[i] / w, 0.0, 1.0):.6f}")
                        norm.append(f"{_clamp(poly[i + 1] / h, 0.0, 1.0):.6f}")
                    lines.append(" ".join([str(cls)] + norm))
                    stats["seg_annotations"] += 1
                    continue
            # 无 segmentation -> 用 bbox 写检测框
            if bbox and len(bbox) >= 4:
                x, y, bw, bh = (float(v) for v in bbox[:4])
                cx = _clamp((x + bw / 2.0) / w, 0.0, 1.0)
                cy = _clamp((y + bh / 2.0) / h, 0.0, 1.0)
                nbw = _clamp(bw / w, 0.0, 1.0)
                nbh = _clamp(bh / h, 0.0, 1.0)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {nbw:.6f} {nbh:.6f}")

        (labels_dir / (stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stats["ok"] += 1

    # 写 classes.txt：按 category_id(1-based) 顺序，class_id = category_id - 1
    # 由于 yolo2coco 已把 category 连续编号，这里 category_id 天然连续，
    # 用 name 或 class_id 数字填充即可。
    max_id = max(cat_map.values(), default=-1)
    names = [str(i) for i in range(max_id + 1)]
    for cat in categories:
        cat_id = int(cat["id"])
        cid = cat_map.get(cat_id, cat_id - 1)
        name = cat.get("name")
        if name is not None and str(name) != "":
            names[cid] = str(name)
    (labels_dir / "classes.txt").write_text(
        "\n".join(names) + ("\n" if names else ""), encoding="utf-8"
    )

    stats["images"] = stats["ok"]
    return stats


def convert(mode, images_dir=None, labels_dir=None, coco_path=None,
            log=print, progress=None):
    """YOLO ↔ COCO 互转入口。mode: 'yolo2coco' / 'coco2yolo'。"""
    if mode == "yolo2coco":
        return yolo_to_coco(images_dir, labels_dir, coco_path, log=log, progress=progress)
    return coco_to_yolo(coco_path, labels_dir, log=log, progress=progress)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO ↔ COCO 标签格式互转")
    parser.add_argument("--mode", "-m", choices=["yolo2coco", "coco2yolo"],
                        required=True, help="转换方向")
    parser.add_argument("--images", "-i", default="", help="images 目录（yolo2coco 必填）")
    parser.add_argument("--labels", "-l", default="", help="labels 目录")
    parser.add_argument("--coco", "-c", default="", help="COCO JSON 路径（输入或输出）")
    parser.add_argument("--out", "-o", default="", help="输出：yolo2coco 时 COCO 路径；coco2yolo 时 labels 目录")
    args = parser.parse_args()

    def log(msg):
        print(msg, flush=True)

    if args.mode == "yolo2coco":
        images_dir = args.images
        labels_dir = args.labels
        coco_out = args.out or args.coco or "_annotations.coco.json"
        if not images_dir:
            parser.error("yolo2coco 需要 --images 目录。")
        if not labels_dir:
            labels_dir = images_dir  # 默认 labels 与 images 同目录
        stats = convert("yolo2coco", images_dir=images_dir, labels_dir=labels_dir,
                        coco_path=coco_out, log=log)
        log(f"\n完成：处理 {stats['ok']} 张，失败 {stats['fail']} 张，"
            f"图片 {stats['images']}，标注 {stats['annotations']}，"
            f"其中分割 {stats['seg_annotations']}。")
        log(f"COCO 已生成：{stats['coco_path']}")
        if stats["fail"]:
            sys.exit(1)
        return

    # coco2yolo
    coco_in = args.coco
    labels_out = args.out or args.labels or "labels"
    if not coco_in:
        parser.error("coco2yolo 需要 --coco 输入文件。")
    stats = convert("coco2yolo", coco_path=coco_in, labels_dir=labels_out, log=log)
    log(f"\n完成：写标签 {stats['ok']} 张，失败 {stats['fail']} 张，"
        f"标注 {stats['annotations']}，其中分割 {stats['seg_annotations']}。")
    log(f"labels 目录：{stats['labels_dir']}")
    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
