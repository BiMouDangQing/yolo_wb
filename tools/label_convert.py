"""标注格式统一转换核心：VOC / ISAT / YOLO / COCO / labelImg 任意互转。

与前端模块 `QT/modules/label_convert.py` 对应（前端复用本文件的 convert()）。

设计：所有格式统一转换为「中间表示（IR）」，再输出到目标格式，彻底消除
各格式之间两两转换的重复代码。IR 采用像素坐标，类别用名称字符串。

IR 结构（list[image]）:
    {
        "file_name": "xxx.jpg",        # 仅文件名（不含路径）
        "width": 1920, "height": 1080, # 像素
        "shapes": [
            {
                "label": "durian",     # 类别名称
                "kind": "detect"|"seg",# 检测框 / 分割多边形
                "bbox": [x1,y1,x2,y2], # 像素外接框（seg 也有）
                "points": [x1,y1,...], # 像素多边形顶点（detect 为 None）
                "group_id": null,       # 尽力保留 labelImg 分组
            }
        ]
    }

格式能力差异：
    - VOC：只有检测框（无多边形）
    - ISAT / labelImg / COCO / YOLO：检测框 + 分割多边形
    - seg → VOC 时降级为外接矩形；detect → seg 时升级为 4 顶点矩形

用法（CLI）:
    python tools/label_convert.py -s yolo -d coco -i ./labels -o ./annotations.json --images ./images
    python tools/label_convert.py -s coco -d yolo -i ./annotations.json -o ./labels
    python tools/label_convert.py -s isat -d voc -i ./isat -o ./xml --images ./images

支持的格式标识：yolo / voc / isat / labelimg / coco
"""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# 格式标识 -> 可读名
FORMATS = {
    "yolo": "YOLO (txt)",
    "voc": "Pascal VOC (XML)",
    "isat": "ISAT (JSON)",
    "labelimg": "labelImg (JSON)",
    "coco": "COCO (JSON)",
}


# ==================== 通用工具 ====================

def read_image_size(path):
    """读取图片显示尺寸 (width, height)；按 EXIF 方向旋转后再取。"""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def _natural_key(name):
    """自然排序键：把数字段转成整数。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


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


def _img_for(images, file_name):
    """按文件名在图片索引里查找，优先 stem 匹配，其次 file_name 完全匹配。"""
    if not images:
        return None
    stem = Path(file_name).stem
    if stem in images:
        return images[stem]
    # 兜底：完全文件名匹配
    for p in images.values():
        if p.name == file_name:
            return p
    return None


def _resolve_image(images, filename, fallback_stem, log, src_name):
    """解析标注对应的图片；提供了 images 目录时校验存在性。

    返回 (resolved_filename, img_path)：
        - 未提供 images 目录 → (filename, None)，不校验（纯格式转换）
        - 提供了但找不到 → (None, None)，调用方应跳过
        - 找到 → (真实图片名, 图片路径)
    """
    if not images:
        return filename, None
    img = _img_for(images, filename)
    if img is None and fallback_stem:
        img = (_img_for(images, fallback_stem + ".jpg")
               or _img_for(images, fallback_stem)
               or _img_for(images, fallback_stem + ".png"))
    if img is None:
        log(f"[跳过] 找不到对应图片：{src_name}")
        return None, None
    return img.name, img


def _size_for(declared_w, declared_h, images, file_name, log=print):
    """确定尺寸：优先标注声明，缺失回退图片。返回 (w, h) 或 (None, None)。"""
    if declared_w and declared_h:
        return int(declared_w), int(declared_h)
    img = _img_for(images, file_name)
    if img is not None:
        try:
            w, h = read_image_size(img)
            return int(w), int(h)
        except Exception as exc:  # noqa: BLE001
            log(f"[警告] 读取图片尺寸失败 {img.name}：{exc}")
    return None, None


def _bbox_from_points(points):
    """从多边形顶点算外接框 [x1,y1,x2,y2]。"""
    xs = points[0::2]
    ys = points[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _points_from_bbox(bbox):
    """把 bbox [x1,y1,x2,y2] 转成 4 顶点矩形多边形。"""
    x1, y1, x2, y2 = bbox
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def _make_shape(label, bbox, points=None, group_id=None):
    """构造一个 IR shape。points 为空则 kind=detect。"""
    if points and len(points) >= 6 and len(points) % 2 == 0:
        return {"label": label, "kind": "seg", "bbox": bbox,
                "points": points, "group_id": group_id}
    return {"label": label, "kind": "detect", "bbox": bbox,
            "points": None, "group_id": group_id}


def _collect_labels(images):
    """收集 IR 中出现的类别名（自然排序，去重）。"""
    names = []
    for im in images:
        for sh in im["shapes"]:
            if sh["label"] and sh["label"] not in names:
                names.append(sh["label"])
    names.sort(key=_natural_key)
    return names


def _read_yaml_classes(path):
    """从 ISAT 的 isat.yaml 读取类别名列表 [name, ...]。

    结构：{label: [{color: '#xxx', name: '类别名'}, ...]}
    也兼容 {label: ['name1', 'name2', ...]} 或顶层列表。
    解析失败返回 []。
    """
    try:
        import yaml
    except ImportError:
        return []
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(data, dict):
        return []
    label = data.get("label") or data.get("labels") or data.get("names") or []
    if not isinstance(label, list):
        return []
    names = []
    for item in label:
        if isinstance(item, str):
            names.append(item.strip())
        elif isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
    return names


def find_isat_yaml(json_dir):
    """在 ISAT 目录（或其上级）查找 isat.yaml，返回路径或 None。"""
    d = Path(json_dir).expanduser()
    for _ in range(3):
        for name in ("isat.yaml", "isat.yml", "classes.yaml", "classes.yml"):
            p = d / name
            if p.is_file():
                return p
        if d.parent == d:
            break
        d = d.parent
    return None


def resolve_classes(images, classes_arg):
    """确定类别顺序 [name, ...]。

    支持：
        - classes.txt 路径（纯文本，每行一个类别）
        - isat.yaml / *.yaml 路径（解析 label[].name）
        - 逗号分隔字符串
        - 空 → 自动收集

    清单（txt/yaml/逗号）提供**优先顺序**；images 里出现但清单未覆盖的类别
    会按自然序追加到末尾，避免丢标注。
    """
    if classes_arg:
        p = Path(classes_arg)
        if p.is_file():
            suffix = p.suffix.lower()
            names = []
            if suffix in (".yaml", ".yml"):
                names = _read_yaml_classes(p)
            if not names:
                names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            names = [x.strip() for x in classes_arg.split(",") if x.strip()]
        if names:
            # 追加清单未覆盖、但 images 里实际出现的类别
            present = set(names)
            extra = [n for n in _collect_labels(images) if n not in present]
            return names + extra
        return names
    return _collect_labels(images)


# ==================== Reader（格式 -> IR） ====================

def _load_yolo_class_names(labels_dir):
    """读 YOLO 目录的类别名列表 [name, ...]（按行号即 class_id）。

    优先 classes.txt，其次 classification.txt；找不到返回 []。
    """
    labels_dir = Path(labels_dir).expanduser()
    for name in ("classes.txt", "classification.txt"):
        p = labels_dir / name
        if p.is_file():
            try:
                return [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            except OSError:
                return []
    return []


def read_yolo(labels_dir, images_dir=None, log=print):
    """读 YOLO txt -> IR。labels_dir 与 images_dir 需提供（YOLO 本身无尺寸）。"""
    labels_dir = Path(labels_dir).expanduser()
    images = find_images(images_dir) if images_dir else {}
    txt_files = sorted(labels_dir.rglob("*.txt"))
    out = []
    # 类别名：数字 class id -> 名称（行号即 id）
    class_names = _load_yolo_class_names(labels_dir)

    def label_of(cls):
        if 0 <= cls < len(class_names):
            return class_names[cls]
        return str(cls)

    # 非 YOLO 标签的辅助文件（类别清单等），跳过不当作标签解析
    AUX_TXT = {"classes.txt", "classification.txt", "names.txt", "labels.txt"}
    for txt in txt_files:
        if txt.name.lower() in AUX_TXT:
            continue
        stem = txt.stem
        detect, seg = _parse_yolo_file(txt)
        img = images.get(stem)
        if img is None:
            log(f"[跳过] 找不到图片（无法确定尺寸）：{txt.name}")
            continue
        try:
            w, h = read_image_size(img)
        except Exception as exc:  # noqa: BLE001
            log(f"[失败] 读图片尺寸 {img.name}：{exc}")
            continue
        shapes = []
        for cls, cx, cy, bw, bh in detect:
            x1 = _clamp(cx - bw / 2.0, 0.0, 1.0) * w
            y1 = _clamp(cy - bh / 2.0, 0.0, 1.0) * h
            x2 = _clamp(cx + bw / 2.0, 0.0, 1.0) * w
            y2 = _clamp(cy + bh / 2.0, 0.0, 1.0) * h
            shapes.append(_make_shape(label_of(cls), [x1, y1, x2, y2]))
        for cls, vals in seg:
            pts = []
            for i in range(0, len(vals), 2):
                pts.append(_clamp(vals[i], 0.0, 1.0) * w)
                pts.append(_clamp(vals[i + 1], 0.0, 1.0) * h)
            shapes.append(_make_shape(label_of(cls), _bbox_from_points(pts), pts))
        out.append({"file_name": img.name, "width": int(w), "height": int(h),
                    "shapes": shapes})
    return out


def _parse_yolo_file(path):
    """解析 YOLO txt，返回 (detect, seg)。detect=[(cls,cx,cy,w,h)], seg=[(cls,vals)]。"""
    detect = []
    seg = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(parts[0])
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if len(vals) == 4:
                detect.append((cls, vals[0], vals[1], vals[2], vals[3]))
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                seg.append((cls, vals))
    except OSError:
        pass
    return detect, seg


def read_voc(xml_dir, images_dir=None, log=print):
    """读 Pascal VOC XML -> IR。"""
    xml_dir = Path(xml_dir).expanduser()
    images = find_images(images_dir) if images_dir else {}
    out = []
    for xml in sorted(xml_dir.rglob("*.xml")):
        root = ET.parse(xml).getroot()
        filename = (root.findtext("filename") or "").strip() or (xml.stem + ".jpg")
        # 提供了 images 目录时，找不到对应图片则跳过（孤立标签不转换）
        filename, img = _resolve_image(images, filename, xml.stem, log, xml.name)
        if filename is None:
            continue
        width = height = None
        size_el = root.find("size")
        if size_el is not None:
            try:
                width = int(float(size_el.findtext("width").strip()))
                height = int(float(size_el.findtext("height").strip()))
            except (AttributeError, TypeError, ValueError):
                width = height = None
        w, h = _size_for(width, height, images, filename, log)
        if w is None:
            log(f"[跳过] 缺少尺寸信息：{xml.name}")
            continue
        shapes = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            bbox = obj.find("bndbox")
            if bbox is None:
                continue
            try:
                x1 = float(bbox.findtext("xmin"))
                y1 = float(bbox.findtext("ymin"))
                x2 = float(bbox.findtext("xmax"))
                y2 = float(bbox.findtext("ymax"))
            except (TypeError, ValueError):
                continue
            if name:
                shapes.append(_make_shape(name, [x1, y1, x2, y2]))
        out.append({"file_name": filename, "width": int(w), "height": int(h),
                    "shapes": shapes})
    return out


def read_isat(json_dir, images_dir=None, log=print):
    """读 ISAT JSON -> IR。"""
    json_dir = Path(json_dir).expanduser()
    images = find_images(images_dir) if images_dir else {}
    out = []
    for jp in sorted(json_dir.rglob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log(f"[跳过] 解析失败 {jp.name}：{exc}")
            continue
        info = data.get("info") or {}
        filename = str(info.get("name") or "").strip() or (jp.stem + ".jpg")
        # info.name 可能是过期的旧文件名（图片已按 json stem 重命名），
        # 优先用 images 目录里真实存在的图片名；提供了 images 目录时，
        # 找不到对应图片则跳过（孤立标签不转换）。
        filename, img = _resolve_image(images, filename, jp.stem, log, jp.name)
        if filename is None:
            continue
        w, h = _size_for(info.get("width"), info.get("height"), images, filename, log)
        if w is None:
            log(f"[跳过] 缺少尺寸信息：{jp.name}")
            continue
        shapes = []
        for obj in data.get("objects") or []:
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("category") or "").strip()
            if not name:
                continue
            points = None
            seg = obj.get("segmentation")
            if seg:
                nums = _flatten_numbers(seg)
                if len(nums) >= 6 and len(nums) % 2 == 0:
                    points = nums
            bbox = None
            if points is None:
                b = obj.get("bbox")
                if b and len(b) >= 4:
                    try:
                        bbox = [float(v) for v in b[:4]]
                    except (TypeError, ValueError):
                        bbox = None
                if bbox:
                    points = _points_from_bbox(bbox)
            if points is None:
                continue
            bb = bbox or _bbox_from_points(points)
            shapes.append(_make_shape(name, bb, points))
        out.append({"file_name": filename, "width": int(w), "height": int(h),
                    "shapes": shapes})
    return out


def read_labelimg(json_dir, images_dir=None, log=print):
    """读 labelImg JSON -> IR。"""
    json_dir = Path(json_dir).expanduser()
    images = find_images(images_dir) if images_dir else {}
    out = []
    for jp in sorted(json_dir.rglob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log(f"[跳过] 解析失败 {jp.name}：{exc}")
            continue
        if "shapes" not in data:
            log(f"[跳过] 非 labelImg 格式（无 shapes）：{jp.name}")
            continue
        filename = str(data.get("imagePath") or "").strip() or (jp.stem + ".jpg")
        # 提供了 images 目录时，找不到对应图片则跳过（孤立标签不转换）
        filename, img = _resolve_image(images, filename, jp.stem, log, jp.name)
        if filename is None:
            continue
        w, h = _size_for(data.get("imageWidth"), data.get("imageHeight"),
                         images, filename, log)
        if w is None:
            log(f"[跳过] 缺少尺寸信息：{jp.name}")
            continue
        shapes = []
        for sh in data.get("shapes") or []:
            name = str(sh.get("label") or "").strip()
            pts = _flatten_numbers(sh.get("points"))
            if len(pts) < 4 or len(pts) % 2 != 0:
                continue
            if not name:
                continue
            if len(pts) == 4:
                # 2 点矩形
                x1, y1, x2, y2 = pts
                bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
                shapes.append(_make_shape(name, bbox))
            else:
                shapes.append(_make_shape(name, _bbox_from_points(pts), pts,
                                          sh.get("group_id")))
        out.append({"file_name": filename, "width": int(w), "height": int(h),
                    "shapes": shapes})
    return out


def read_coco(coco_path, images_dir=None, log=print):
    """读 COCO JSON -> IR。"""
    coco_path = Path(coco_path).expanduser()
    try:
        doc = json.loads(coco_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        log(f"COCO 解析失败：{exc}")
        return []
    cat_name = {}
    for cat in doc.get("categories") or []:
        cat_name[int(cat["id"])] = str(cat.get("name") or cat["id"])
    ann_by_image = {}
    for ann in doc.get("annotations") or []:
        ann_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    out = []
    for im in doc.get("images") or []:
        img_id = int(im["id"])
        w = int(im.get("width", 0))
        h = int(im.get("height", 0))
        if not w or not h:
            log(f"[跳过] 缺少尺寸信息：image_id={img_id}")
            continue
        shapes = []
        for ann in ann_by_image.get(img_id, []):
            cid = int(ann["category_id"])
            label = cat_name.get(cid, str(cid))
            seg = ann.get("segmentation")
            if seg and isinstance(seg, list) and seg:
                poly = seg[0] if isinstance(seg[0], list) else seg
                if len(poly) >= 6 and len(poly) % 2 == 0:
                    pts = [float(v) for v in poly]
                    shapes.append(_make_shape(label, _bbox_from_points(pts), pts))
                    continue
            bbox = ann.get("bbox")
            if bbox and len(bbox) >= 4:
                x, y, bw, bh = (float(v) for v in bbox[:4])
                shapes.append(_make_shape(label, [x, y, x + bw, y + bh]))
        out.append({"file_name": im.get("file_name") or f"{img_id}.jpg",
                    "width": w, "height": h, "shapes": shapes})
    return out


def _flatten_numbers(value):
    """递归展开嵌套数字列表，返回一维 float 列表。"""
    nums = []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        for item in value:
            nums.extend(_flatten_numbers(item))
    return nums


# ==================== Writer（IR -> 格式） ====================

def write_yolo(images, labels_dir, classes=None, log=print):
    """IR -> YOLO txt + classes.txt。"""
    labels_dir = Path(labels_dir).expanduser()
    labels_dir.mkdir(parents=True, exist_ok=True)
    class_map = {name: i for i, name in enumerate(resolve_classes(images, classes))}
    for im in images:
        w, h = im["width"], im["height"]
        lines = []
        for sh in im["shapes"]:
            cls = class_map.get(sh["label"])
            if cls is None:
                log(f"[警告] 未知类别 '{sh['label']}'，已忽略")
                continue
            if sh["kind"] == "seg" and sh["points"]:
                norm = []
                for i in range(0, len(sh["points"]), 2):
                    norm.append(f"{_clamp(sh['points'][i] / w, 0.0, 1.0):.6f}")
                    norm.append(f"{_clamp(sh['points'][i + 1] / h, 0.0, 1.0):.6f}")
                lines.append(" ".join([str(cls)] + norm))
            else:
                x1, y1, x2, y2 = sh["bbox"]
                cx = _clamp((x1 + x2) / 2.0 / w, 0.0, 1.0)
                cy = _clamp((y1 + y2) / 2.0 / h, 0.0, 1.0)
                bw = _clamp((x2 - x1) / w, 0.0, 1.0)
                bh = _clamp((y2 - y1) / h, 0.0, 1.0)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = Path(im["file_name"]).stem
        (labels_dir / (stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if class_map:
        (labels_dir / "classes.txt").write_text(
            "\n".join(name for name, _ in sorted(class_map.items(), key=lambda kv: kv[1])) + "\n",
            encoding="utf-8")


def write_voc(images, xml_dir, classes=None, log=print):
    """IR -> Pascal VOC XML。seg 降级为外接矩形。"""
    xml_dir = Path(xml_dir).expanduser()
    xml_dir.mkdir(parents=True, exist_ok=True)
    for im in images:
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "images"
        ET.SubElement(root, "filename").text = im["file_name"]
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(int(im["width"]))
        ET.SubElement(size, "height").text = str(int(im["height"]))
        ET.SubElement(size, "depth").text = "3"
        for sh in im["shapes"]:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = sh["label"]
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bbox = ET.SubElement(obj, "bndbox")
            x1, y1, x2, y2 = sh["bbox"]
            ET.SubElement(bbox, "xmin").text = str(int(round(x1)))
            ET.SubElement(bbox, "ymin").text = str(int(round(y1)))
            ET.SubElement(bbox, "xmax").text = str(int(round(x2)))
            ET.SubElement(bbox, "ymax").text = str(int(round(y2)))
        stem = Path(im["file_name"]).stem
        tree = ET.ElementTree(root)
        tree.write(xml_dir / (stem + ".xml"), encoding="utf-8", xml_declaration=True)


def write_isat(images, json_dir, classes=None, log=print):
    """IR -> ISAT JSON。"""
    json_dir = Path(json_dir).expanduser()
    json_dir.mkdir(parents=True, exist_ok=True)
    for im in images:
        objects = []
        for sh in im["shapes"]:
            obj = {
                "category": sh["label"],
                "group": 1,
                "layer": 1.0,
                "iscrowd": 0,
                "note": "",
                "area": (sh["bbox"][2] - sh["bbox"][0]) * (sh["bbox"][3] - sh["bbox"][1]),
            }
            if sh["kind"] == "seg" and sh["points"]:
                obj["segmentation"] = [[sh["points"][i], sh["points"][i + 1]]
                                       for i in range(0, len(sh["points"]), 2)]
                obj["bbox"] = sh["bbox"]
            else:
                obj["segmentation"] = [_points_from_bbox(sh["bbox"])]
                obj["bbox"] = sh["bbox"]
            objects.append(obj)
        doc = {
            "info": {
                "description": "ISAT", "folder": "", "name": im["file_name"],
                "width": int(im["width"]), "height": int(im["height"]),
                "depth": 3, "note": "",
            },
            "objects": objects,
        }
        stem = Path(im["file_name"]).stem
        (json_dir / (stem + ".json")).write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_labelimg(images, json_dir, classes=None, log=print):
    """IR -> labelImg JSON。detect 写 rectangle（2 点），seg 写 polygon。"""
    json_dir = Path(json_dir).expanduser()
    json_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    edit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for im in images:
        shapes = []
        for sh in im["shapes"]:
            if sh["kind"] == "seg" and sh["points"]:
                pts = [[sh["points"][i], sh["points"][i + 1]]
                       for i in range(0, len(sh["points"]), 2)]
                shape_type = "polygon"
            else:
                x1, y1, x2, y2 = sh["bbox"]
                pts = [[x1, y1], [x2, y2]]
                shape_type = "rectangle"
            shapes.append({
                "other_data": {"label_color": [0, 255, 16]},
                "label": sh["label"],
                "points": pts,
                "group_id": sh.get("group_id"),
                "description": "",
                "shape_type": shape_type,
                "flags": {},
            })
        doc = {
            "version": "5.3.1", "lastEditTime": edit_time, "lastEditUser": "",
            "flags": {}, "imagePath": im["file_name"],
            "imageHeight": int(im["height"]), "imageWidth": int(im["width"]),
            "isLabel": 0, "flowVer": 1, "ifEncrypt": 0,
            "shapes": shapes, "imageData": None,
        }
        stem = Path(im["file_name"]).stem
        (json_dir / (stem + ".json")).write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_coco(images, coco_path, classes=None, log=print):
    """IR -> COCO JSON（合并单个文件）。

    coco_path 可以是 .json 文件路径，也可以是目录（自动写入目录下
    _annotations.coco.json）。
    """
    coco_path = Path(coco_path).expanduser()
    # 目录 → 生成默认文件名；文件 → 原样使用
    if coco_path.is_dir() or (coco_path.suffix.lower() != ".json" and not coco_path.exists()):
        coco_path = coco_path / "_annotations.coco.json"
    coco_path.parent.mkdir(parents=True, exist_ok=True)
    names = resolve_classes(images, classes)
    categories = [{"id": i + 1, "name": name, "supercategory": "none"}
                  for i, name in enumerate(names)]
    name_to_cat = {name: i + 1 for i, name in enumerate(names)}
    images_out = []
    annotations = []
    ann_id = 1
    for img_id, im in enumerate(images, 1):
        images_out.append({"id": img_id, "file_name": im["file_name"],
                           "width": int(im["width"]), "height": int(im["height"])})
        for sh in im["shapes"]:
            cat_id = name_to_cat.get(sh["label"])
            if cat_id is None:
                continue
            x1, y1, x2, y2 = sh["bbox"]
            bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
            area = round((x2 - x1) * (y2 - y1), 2)
            ann = {"id": ann_id, "image_id": img_id, "category_id": cat_id,
                   "bbox": bbox, "area": area, "iscrowd": 0}
            if sh["kind"] == "seg" and sh["points"]:
                ann["segmentation"] = [[round(v, 2) for v in sh["points"]]]
            annotations.append(ann)
            ann_id += 1
    doc = {"images": images_out, "annotations": annotations, "categories": categories}
    coco_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ==================== 分派 ====================

READERS = {
    "yolo": read_yolo,
    "voc": read_voc,
    "isat": read_isat,
    "labelimg": read_labelimg,
    "coco": read_coco,
}

WRITERS = {
    "yolo": write_yolo,
    "voc": write_voc,
    "isat": write_isat,
    "labelimg": write_labelimg,
    "coco": write_coco,
}


def convert(src_fmt, dst_fmt, src_path, dst_path, images_dir=None,
            classes=None, log=print, progress=None):
    """统一转换：src_fmt -> IR -> dst_fmt。返回 IR（供上层做预览/验证）。"""
    if src_fmt not in READERS or dst_fmt not in WRITERS:
        log(f"不支持的格式：src={src_fmt}, dst={dst_fmt}")
        return []
    reader = READERS[src_fmt]
    writer = WRITERS[dst_fmt]

    log(f"读取 {FORMATS.get(src_fmt, src_fmt)}：{src_path}")
    images = reader(src_path, images_dir, log=log)
    if not images:
        log("没有解析到任何标注。")
        return []

    # ISAT 源且未显式指定类别时，自动发现同目录的 isat.yaml 作为类别顺序来源
    if src_fmt == "isat" and not classes:
        yaml_path = find_isat_yaml(src_path)
        if yaml_path is not None:
            names = _read_yaml_classes(yaml_path)
            if names:
                classes = str(yaml_path)
                log(f"自动读取 ISAT 类别：{yaml_path}（{len(names)} 类）")

    total = len(images)
    for i, im in enumerate(images, 1):
        if progress:
            progress(i, total)

    log(f"写出 {FORMATS.get(dst_fmt, dst_fmt)}：{dst_path}（{total} 张）")
    writer(images, dst_path, classes, log=log)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description="标注格式统一互转（VOC/ISAT/YOLO/COCO/labelImg）")
    parser.add_argument("--src", "-s", required=True, choices=list(READERS),
                        help="源格式")
    parser.add_argument("--dst", "-d", required=True, choices=list(WRITERS),
                        help="目标格式")
    parser.add_argument("--input", "-i", required=True, help="源路径（目录或文件）")
    parser.add_argument("--output", "-o", required=True, help="目标路径（目录或文件）")
    parser.add_argument("--images", default="", help="图片目录（YOLO 源必填，其他格式回退尺寸用）")
    parser.add_argument("--classes", "-c", default="", help="类别：逗号分隔或 classes.txt 路径；留空自动收集")
    args = parser.parse_args()

    def log(msg):
        print(msg, flush=True)

    convert(args.src, args.dst, args.input, args.output,
            images_dir=args.images or None, classes=args.classes, log=log)


if __name__ == "__main__":
    main()
