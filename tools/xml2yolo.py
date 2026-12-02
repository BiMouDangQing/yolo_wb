"""
把 Pascal VOC 格式的 XML 标注转换成 YOLO 训练格式的 txt，
并把没有标注的图片筛选出来复制/移动到单独文件夹。

XML 格式（LabelImg / Pascal VOC）示例:
    <annotation>
        <filename>xxx.jpg</filename>
        <size><width>1920</width><height>1080</height><depth>3</depth></size>
        <object>
            <name>类别名</name>
            <bndbox>
                <xmin>100</xmin><ymin>200</ymin>
                <xmax>300</xmax><ymax>400</ymax>
            </bndbox>
        </object>
    </annotation>

YOLO txt 格式（每行一个框，坐标归一化到 0-1）:
    class_id  x_center  y_center  width  height

用法:
    # 基本转换（xml 与图片同目录，txt 写到 xml 旁边）
    python tools/xml2yolo.py -i ./images

    # xml 单独存放，txt 输出到 labels 目录
    python tools/xml2yolo.py -i ./images -x ./Annotations -l ./labels

    # 指定类别（逗号分隔，顺序即 class_id），并把无标注图片移动到 unlabeled
    python tools/xml2yolo.py -i ./images -c "durian,background" --move
"""

import argparse
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# 可识别的图片格式(大写扩展名)
SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# ==================== 配置区(直接在这里修改) ====================
IMAGES_DIR = ""          # 图片目录（必填）
XML_DIR = ""             # XML 标注目录；留空表示与图片同目录
LABELS_DIR = ""          # YOLO txt 输出目录；留空表示写到 xml 旁边
UNLABELED_DIR = ""       # 无标注图片输出目录；留空表示 images 同级下的 unlabeled
CLASSES = ""             # 类别：逗号分隔（如 "durian,background"）或 classes.txt 路径；留空自动收集
MOVE_UNLABELED = False   # True: 移动无标注图片；False: 复制
NO_UNLABELED = False     # True: 不筛选无标注图片
# ================================================================


def parse_xml(path: Path):
    """解析单个 XML，返回 (filename, width, height, [(name, xmin, ymin, xmax, ymax), ...])。"""
    root = ET.parse(path).getroot()

    filename = (root.findtext("filename") or "").strip()

    width = height = None
    size_el = root.find("size")
    if size_el is not None:
        try:
            width = int(float(size_el.findtext("width").strip()))
            height = int(float(size_el.findtext("height").strip()))
        except (AttributeError, TypeError, ValueError):
            width = height = None

    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        try:
            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))
        except (TypeError, ValueError):
            # 兼容 x1/y1/x2/y2 形式的标注
            try:
                xmin = float(bbox.findtext("x1"))
                ymin = float(bbox.findtext("y1"))
                xmax = float(bbox.findtext("x2"))
                ymax = float(bbox.findtext("y2"))
            except (TypeError, ValueError):
                continue
        if name:
            boxes.append((name, xmin, ymin, xmax, ymax))
    return filename, width, height, boxes


def read_image_size(path: Path):
    """从图片读取 (width, height)，用于 XML 缺失 size 时回退。

    按 EXIF 方向旋转后再取尺寸，避免手机竖拍照片（Orientation=6 等）
    宽高对调，导致标签整体偏移。与 dedup/converter/split/heic2jpg 等模块
    保持一致。
    """
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def to_yolo_line(name, xmin, ymin, xmax, ymax, width, height, class_map):
    """把一个 bndbox 转成 YOLO 行；类别不在映射中返回 None。"""
    cls = class_map.get(name)
    if cls is None:
        return None
    cx = (xmin + xmax) / 2.0 / width
    cy = (ymin + ymax) / 2.0 / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height
    # 防越界
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    bw = max(0.0, min(1.0, bw))
    bh = max(0.0, min(1.0, bh))
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _natural_key(name):
    """自然排序键：把数字段转成整数，使 2-xxx 排在 10-xxx 之前。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def parse_xml_seg(path: Path):
    """解析单个 XML，返回 (filename, width, height, [(name, points), ...])。

    XML 只有矩形框（bndbox），没有多边形，因此把每个 bbox 转成矩形多边形
    [x1,y1,x2,y1,x2,y2,x1,y2]，用于输出 YOLO-seg 格式。
    """
    filename, width, height, boxes = parse_xml(path)
    objects = [
        (name, [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax])
        for name, xmin, ymin, xmax, ymax in boxes
    ]
    return filename, width, height, objects


def to_yolo_seg_line(name, points, width, height, class_map):
    """把一个多边形转成 YOLO-seg 行（class x1 y1 x2 y2 ...）；类别不在映射中返回 None。"""
    cls = class_map.get(name)
    if cls is None:
        return None
    norm = []
    for i in range(0, len(points), 2):
        x = max(0.0, min(1.0, points[i] / width))
        y = max(0.0, min(1.0, points[i + 1] / height))
        norm.append(f"{x:.6f}")
        norm.append(f"{y:.6f}")
    return " ".join([str(cls)] + norm)


def resolve_classes(records, classes_arg):
    """确定类别映射 {name: id}；支持逗号分隔 / classes.txt 文件 / 自动收集。"""
    if classes_arg:
        p = Path(classes_arg)
        if p.is_file():
            names = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            names = [x.strip() for x in classes_arg.split(",") if x.strip()]
        return {name: i for i, name in enumerate(names)}

    # 自动收集：按类别名自然排序，保证 class_id 稳定、可预期（而非依赖文件首次出现顺序）
    names = []
    for _, _, _, _, boxes in records:
        for name, *_ in boxes:
            if name and name not in names:
                names.append(name)
    names.sort(key=_natural_key)
    return {name: i for i, name in enumerate(names)}


def verify_roundtrip(lines, items, width, height, is_seg=False, tol=1.0, img_size=None):
    """反算转换后的 YOLO 行回像素坐标，与原始标注逐条对比，验证标签是否同步正确。

    items 为原始标注：
      - detect: [(name, xmin, ymin, xmax, ymax), ...]
      - seg:    [(name, points), ...]，points 为 [x1,y1,x2,y2,...]

    width/height 为转换时所用的尺寸（标注文件声明的尺寸）。
    img_size 为图片的显示尺寸 (w, h)（已按 EXIF 方向旋转），可选；提供后用于
    交叉验证：若标注尺寸与图片显示尺寸不一致（如 EXIF 宽高对调），说明标签
    极可能偏移，会额外报告。

    返回 (matched, total, max_err, details)：
      - matched: 通过验证的框数（行数一致且每条偏差 ≤ tol）
      - total:   原始框数
      - max_err: 最大坐标偏差（像素）；行数不一致时为 inf
      - details: 异常说明列表（空表示全部通过）
    """
    total = len(items)
    details = []

    # 尺寸交叉验证：标注声明尺寸 vs 图片显示尺寸
    if img_size and (int(width), int(height)) != (int(img_size[0]), int(img_size[1])):
        details.append(
            f"尺寸不匹配：标注 {int(width)}x{int(height)} vs 图片 {int(img_size[0])}x{int(img_size[1])}"
        )

    if len(lines) != total:
        details.append(f"框数不一致：输出 {len(lines)} 行，原始 {total} 框")
        return 0, total, float("inf"), details

    matched = 0
    max_err = 0.0

    for idx, (line, item) in enumerate(zip(lines, items), 1):
        parts = line.split()
        if not parts:
            details.append(f"第 {idx} 框：空行")
            continue

        try:
            if is_seg:
                coords = [float(v) for v in parts[1:]]
                if len(coords) % 2 != 0:
                    details.append(f"第 {idx} 框：坐标数不为偶数")
                    continue
                orig = item[1]  # points
                n = min(len(coords), len(orig))
                err = 0.0
                for k in range(n):
                    px = coords[k] * width if k % 2 == 0 else coords[k] * height
                    err = max(err, abs(px - orig[k]))
            else:
                cx, cy, w, h = (float(v) for v in parts[1:5])
                rxmin = (cx - w / 2.0) * width
                rymin = (cy - h / 2.0) * height
                rxmax = (cx + w / 2.0) * width
                rymax = (cy + h / 2.0) * height
                xmin, ymin, xmax, ymax = item[1:5]
                err = max(
                    abs(rxmin - xmin), abs(rymin - ymin),
                    abs(rxmax - xmax), abs(rymax - ymax),
                )
        except (ValueError, TypeError, IndexError):
            details.append(f"第 {idx} 框：无法解析")
            continue

        max_err = max(max_err, err)
        if err <= tol:
            matched += 1
        else:
            details.append(f"第 {idx} 框：最大偏差 {err:.1f}px")

    return matched, total, max_err, details


def _count_out_of_bounds(boxes, w, h, is_seg, tol=2.0):
    """统计在尺寸 (w, h) 下越界的框数（越界超过 tol 像素才计，容差覆盖标注边缘误差）。

    坐标若基于正确尺寸，框必然落在图内；若尺寸方向错误（如 EXIF 宽高对调），
    框会大幅越界。这是判断「坐标究竟基于哪个尺寸」的可靠信号。
    """
    bad = 0
    for item in boxes:
        if is_seg:
            _, points = item
            for i in range(0, len(points), 2):
                if points[i] < -tol or points[i] > w + tol or points[i + 1] < -tol or points[i + 1] > h + tol:
                    bad += 1
                    break
        else:
            _, xmin, ymin, xmax, ymax = item
            if xmin < -tol or ymin < -tol or xmax > w + tol or ymax > h + tol:
                bad += 1
    return bad


def repair_lines(lines, boxes, width, height, img_size, is_seg, class_map):
    """尝试用图片显示尺寸重新归一化坐标，修复「标注尺寸与图片尺寸不一致」导致的偏移。

    方向判定用越界检测而非盲目重归一化：坐标若基于正确尺寸必然落在图内，
    基于错误尺寸会大幅越界。仅当「标注尺寸下越界、图片尺寸下不越界」才说明
    坐标基于图片显示尺寸、值得修复；其余情况（标注尺寸正确、或两边都越界/
    都不越界无法判定）一律返回 None，交由调用方隔离，绝不盲目改动。

    修复后再做坐标往返验证，全部通过才返回修复后的 lines。

    返回 (repaired_lines, matched, total, max_err) 或 None（不修复/无法修复）。
    """
    if not img_size:
        return None
    nw, nh = int(img_size[0]), int(img_size[1])
    if (int(width), int(height)) == (nw, nh):
        return None

    bad_annot = _count_out_of_bounds(boxes, width, height, is_seg)
    bad_img = _count_out_of_bounds(boxes, nw, nh, is_seg)

    # 只有「标注尺寸越界、图片尺寸不越界」才说明坐标基于图片显示尺寸，值得修复。
    if bad_annot == 0 or bad_img > 0:
        return None

    new_lines = []
    for item in boxes:
        if is_seg:
            name, points = item
            line = to_yolo_seg_line(name, points, nw, nh, class_map)
        else:
            name, xmin, ymin, xmax, ymax = item
            line = to_yolo_line(name, xmin, ymin, xmax, ymax, nw, nh, class_map)
        if line is not None:
            new_lines.append(line)

    if len(new_lines) != len(lines):
        return None

    # 修复后验证：往返恒等 + 修复后的坐标不应越界
    matched, total, max_err, details = verify_roundtrip(
        new_lines, boxes, nw, nh, is_seg, img_size=None)
    if details:
        return None
    if _count_out_of_bounds(boxes, nw, nh, is_seg) > 0:
        return None
    return new_lines, matched, total, max_err


def main() -> None:
    parser = argparse.ArgumentParser(description="XML 标注转 YOLO 格式，并筛选无标注图片")
    parser.add_argument("--images", "-i", default=IMAGES_DIR, help="图片目录（必填）")
    parser.add_argument("--xml", "-x", default=XML_DIR, help="XML 标注目录（默认与图片同目录）")
    parser.add_argument("--labels", "-l", default=LABELS_DIR, help="YOLO txt 输出目录（默认写到 xml 旁边）")
    parser.add_argument("--unlabeled", "-u", default=UNLABELED_DIR, help="无标注图片输出目录（默认 images 同级下的 unlabeled）")
    parser.add_argument("--classes", "-c", default=CLASSES, help="类别：逗号分隔或 classes.txt 路径；留空自动收集")
    parser.add_argument("--move", action="store_true", default=MOVE_UNLABELED, help="移动无标注图片（默认复制）")
    parser.add_argument("--no-unlabeled", action="store_true", default=NO_UNLABELED, help="不筛选无标注图片")
    parser.add_argument("--out-format", choices=["detect", "seg"], default="detect",
                        help="输出格式：detect=检测框(class cx cy w h)，seg=分割多边形(class x1 y1 x2 y2 ...)")
    args = parser.parse_args()

    images_dir = Path(args.images).expanduser().resolve()
    if not images_dir.is_dir():
        raise SystemExit(f"图片目录不存在: {images_dir}")

    xml_dir = Path(args.xml).expanduser().resolve() if args.xml else images_dir
    if not xml_dir.is_dir():
        raise SystemExit(f"XML 目录不存在: {xml_dir}")

    # 1. 收集图片（stem -> 路径）
    images = {
        p.stem: p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    }
    if not images:
        raise SystemExit("图片目录中没有找到图片。")

    # 2. 收集 XML
    xml_files = sorted(
        p for p in xml_dir.rglob("*")
        if p.is_file() and p.suffix.upper() == ".XML"
    )
    if not xml_files:
        raise SystemExit("没有找到 XML 标注文件。")

    # 3. 解析所有 XML
    is_seg = args.out_format == "seg"
    parse_fn = parse_xml_seg if is_seg else parse_xml
    records = []
    for xml_path in xml_files:
        try:
            records.append((xml_path, *parse_fn(xml_path)))
        except ET.ParseError as exc:
            print(f"[跳过] XML 解析失败 {xml_path}: {exc}")

    # 4. 类别映射
    class_map = resolve_classes(records, args.classes)

    labels_dir = Path(args.labels).expanduser() if args.labels else None
    if labels_dir:
        labels_dir.mkdir(parents=True, exist_ok=True)

    # 5. 转换并写 txt
    ok_count = fail_count = 0
    verify_ok = verify_bad = 0
    repaired_count = 0
    annotated_stems = set()
    verify_failed_dir = (labels_dir if labels_dir else xml_dir) / "verify_failed"
    for xml_path, filename, width, height, boxes in records:
        # XML 缺少 size 时从图片回退读取尺寸
        if not width or not height:
            img_path = images.get(xml_path.stem)
            if img_path:
                try:
                    width, height = read_image_size(img_path)
                except Exception as exc:  # noqa: BLE001
                    print(f"[失败] 无法读取图片尺寸 {img_path}: {exc}")

        if not width or not height:
            fail_count += 1
            print(f"[失败] 缺少尺寸信息: {xml_path}")
            continue

        lines = []
        for item in boxes:
            if is_seg:
                name, points = item
                line = to_yolo_seg_line(name, points, width, height, class_map)
            else:
                name, xmin, ymin, xmax, ymax = item
                line = to_yolo_line(name, xmin, ymin, xmax, ymax, width, height, class_map)
            if line is not None:
                lines.append(line)
            else:
                print(f"[警告] 未知类别 '{name}'（{xml_path.name}），已忽略")

        if lines:
            # 有有效框 → 已标注
            dst = (labels_dir / (xml_path.stem + ".txt")) if labels_dir else xml_path.with_suffix(".txt")
            ok_count += 1
            annotated_stems.add(xml_path.stem)
            if filename:
                annotated_stems.add(Path(filename).stem)
            print(f"[成功] {xml_path.name} -> {dst.name}（{len(lines)} 个框）")

            # 验证：反算 YOLO 行与原始标注对比，并用图片显示尺寸交叉检查
            img_size = None
            img_path = images.get(xml_path.stem)
            if img_path:
                try:
                    img_size = read_image_size(img_path)
                except Exception:
                    img_size = None
            matched, total, max_err, details = verify_roundtrip(
                lines, boxes, width, height, is_seg, img_size=img_size)
            if details:
                # 尝试用图片显示尺寸重新归一化，自动修复「尺寸不匹配」导致的偏移
                repaired = repair_lines(lines, boxes, width, height, img_size, is_seg, class_map)
                if repaired is not None:
                    lines, matched, total, max_err = repaired
                    repaired_count += 1
                    dst = (labels_dir / (xml_path.stem + ".txt")) if labels_dir else xml_path.with_suffix(".txt")
                    print(f"[已修复] {xml_path.name}: 按图片显示尺寸 {int(img_size[0])}x{int(img_size[1])} 重新归一化，"
                          f"重新验证 {matched}/{total} 框通过（最大偏差 {max_err:.2f}px）")
                else:
                    verify_bad += 1
                    print(f"[验证异常] {xml_path.name}: {'; '.join(details)}")
                    # 异常标签隔离到 verify_failed/ 目录，避免混入正常 labels
                    verify_failed_dir.mkdir(parents=True, exist_ok=True)
                    dst = verify_failed_dir / (xml_path.stem + ".txt")
                    print(f"          已隔离到: {dst}（不写入正常 labels）")
            else:
                verify_ok += 1
                print(f"[验证通过] {xml_path.name}: {matched}/{total} 框坐标一致（最大偏差 {max_err:.2f}px）")
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            # 0 个有效框 → 视为无标注（与分析口径一致）
            print(f"[无标注] {xml_path.name}（0 个有效框）")

    # 6. 保存 classes.txt
    classes_out = (labels_dir if labels_dir else xml_dir) / "classes.txt"
    classes_out.write_text(
        "\n".join(name for name, _ in sorted(class_map.items(), key=lambda kv: kv[1])) + "\n",
        encoding="utf-8",
    )
    print(f"类别映射（共 {len(class_map)} 类）: {class_map}")
    print(f"已保存: {classes_out}")

    # 7. 筛选无标注图片
    if not args.no_unlabeled:
        unlabeled = sorted(
            (img for stem, img in images.items() if stem not in annotated_stems),
            key=lambda p: str(p),
        )
        if unlabeled:
            unlabeled_dir = (
                Path(args.unlabeled).expanduser().resolve()
                if args.unlabeled else images_dir.parent / "unlabeled"
            )
            unlabeled_dir.mkdir(parents=True, exist_ok=True)
            moved = 0
            for img in unlabeled:
                dst = unlabeled_dir / img.name
                if dst.exists():
                    print(f"[跳过] 目标已存在: {dst}")
                    continue
                if args.move:
                    shutil.move(str(img), str(dst))
                else:
                    shutil.copy2(img, dst)
                moved += 1
            print(f"\n无标注图片 {len(unlabeled)} 张，已{'移动' if args.move else '复制'} {moved} 张到: {unlabeled_dir}")
        else:
            print("\n所有图片都有标注。")

    print(f"\n完成：转换 {ok_count} 张标注，失败 {fail_count} 张。")
    print(f"验证：通过 {verify_ok} 个，自动修复 {repaired_count} 个，异常 {verify_bad} 个。")
    if verify_bad:
        print(f"异常标签已隔离到: {verify_failed_dir}（未写入正常 labels）。")
        sys.exit(2)


if __name__ == "__main__":
    main()
