"""
ISAT JSON 标注 → labelImg（X-AnyLabeling 系）JSON 标注 转换工具。

与前端「标注转换」模块的 labelImg JSON 输出模式共用本文件的转换核心
（`convert()`），保证 CLI 与界面行为一致。

-------------------- 输出模板（字段名与顺序严格一致） --------------------

{
  "version": "5.3.1",
  "lastEditTime": "2026-11-03 14:45:33",
  "lastEditUser": "xm",
  "flags": {},
  "imagePath": "612.bmp",
  "imageHeight": 3072,
  "imageWidth": 4096,
  "isLabel": 0,
  "flowVer": 1,
  "ifEncrypt": 0,
  "shapes": [
    {
      "other_data": {
        "label_color": [0, 255, 16]
      },
      "label": "2-Puncture",
      "points": [[1522.44898, 1618.367347], ...],
      "group_id": null,
      "description": "",
      "shape_type": "polygon",
      "flags": {}
    }
  ],
  "imageData": null
}

-------------------- 支持的输入 --------------------

1. ISAT 新版：
   {"info": {"name": "x.bmp", "width": 4096, "height": 3072},
    "objects": [{"category": "2-Puncture", "segmentation": [[x, y, x, y, ...]],
                 "bbox": [x1, y1, x2, y2], "note": ""}]}

2. ISAT 旧版：
   {"info": {"name": "x.bmp", "width": 4096, "height": 3072},
    "objects": [{"category": "2-Puncture", "segmentation": [x, y, x, y, ...],
                 "bbox": [x1, y1, x2, y2]}]}

3. labelImg / X-AnyLabeling（本身就是目标格式，用于格式校验与规范化重写）。

输入格式按「是否含 shapes 字段」自动识别，无需手工指定。

-------------------- 关键处理规则 --------------------

- 顶点数 >= 3 → shape_type = "polygon"；2 点（bbox / 4 个数字）→ "rectangle"。
- `category` 为纯数字时按 classes 顺序映射成类别名（如 "2" → "2-Puncture"）；
  非数字类别原样保留。``--classes "0:0-apple,1:1-LightBruise"`` 可显式指定 ID→名。
- `label_color` 按类别名全局统一分配（首个类别即模板中的 [0, 255, 16]）；
  输入本身已是 labelImg 格式时保留原颜色。
- 标注声明尺寸与图片实际尺寸不一致时：等比（宽高比一致，容差 1%）则按图片
  实际尺寸等比缩放顶点并校正尺寸；非等比无法判定方向，判为验证异常并隔离。
- `group_id` 仅在输入为 labelImg 格式时保留；ISAT 的 `group` 语义不同，输出 null。
- 顶点保留 6 位小数（模板实测最大 6 位）。
- 排版与模板一致：缩进 2 空格、CRLF 换行、文件末尾无空行。
- 空标注（无任何框）同样写出 `"shapes": []`，不跳过，保证标注集完整、可无损往返。
- labelImg 输入按原字段集回写：模板实测有两套字段集（49 个含 `ifEncrypt`、
  20 个不含），回写时保持一致，可做到与原文件逐字节相同。

-------------------- ISAT 缺失字段的取值依据 --------------------

模板目录（69 个 labelImg JSON）与 ISAT 目录（899 个标注）逐字段比对后，对 ISAT
没有的字段按下表取值；取值优先取模板实测值，其次取 ISAT `isat.yaml` 中声明的值。

    字段              取值                          依据
    ---------------   ---------------------------   ----------------------------------
    version           "5.3.1"                       模板 69/69 均为 5.3.1
    lastEditTime      转换时刻（YYYY-MM-DD HH:MM:SS） 模板为标注时刻，转换即新标注
    lastEditUser      ""（可用 --user 指定）          模板为标注人（xm/lxj/xyx），
                                                    ISAT 无此信息，不臆造
    flags             {}                            模板 69/69 均为空对象
    isLabel           0                             模板 69/69 均为 0
    flowVer           1                             模板 69/69 均为 1
    ifEncrypt         0                             模板含该字段的文件均为 0
    imageData         null                          模板 69/69 均为 null
    imagePath         实际图片名；找不到图片时取           模板恒等于自身文件名 + 扩展名
                      "<文件名主干>" + info.name 扩展名
    shapes[].group_id null                         模板 307/307 均为 null
    shapes[].description ""                          模板 303/307 为空串
    shapes[].flags    {}                            模板 307/307 均为空对象
    shapes[].shape_type 顶点 >= 3 → polygon           模板 307/307 均为 polygon；
                      顶点 == 2 → rectangle          bbox 回退时按矩形
    other_data.label_color 见 assign_colors()        模板实测 + isat.yaml 声明色

-------------------- 退出码 --------------------

    0   = 全部成功（跳过的不算失败）
    1   = 有失败（参数/路径错误、解析失败、未预期异常）
    2   = 有标签验证异常（已隔离到 verify_failed/）
    130 = 被 Ctrl+C 中断

用法:
    # ISAT JSON 与图片同目录，输出到 out
    python tools/isat2labelimg.py -i ./images -o ./labelimg

    # ISAT JSON 单独存放，数字类别映射成名称
    python tools/isat2labelimg.py -i ./images -j ./jsons -o ./out -c "0-apple,1-LightBruise,2-Puncture"
"""

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# 输出模板的固定字段（取值依据见文件头「ISAT 缺失字段的取值依据」）
TEMPLATE_VERSION = "5.3.1"
TEMPLATE_FLAGS = {}
TEMPLATE_IS_LABEL = 0
TEMPLATE_FLOW_VER = 1
TEMPLATE_IF_ENCRYPT = 0
TEMPLATE_IMAGE_DATA = None
# ISAT 输入时是否输出 ifEncrypt 键：以用户指定的模板 612.json 为准（含该键）
TEMPLATE_HAS_IF_ENCRYPT = True
TEMPLATE_DESCRIPTION = ""
TEMPLATE_EDIT_USER = ""

# 顶点保留的小数位：模板 69 个文件实测最大 6 位
POINT_DECIMALS = 6

# 模板中实测出现的类别色（优先级最高，保证与模板输出完全一致）
TEMPLATE_COLORS = {
    "2-Puncture": [0, 255, 16],
    "3-Russet": [255, 255, 24],
}

# ISAT 目录 isat.yaml 中声明的类别色（模板未覆盖的类别取此值）
YAML_COLORS = {
    "__background__": [0, 0, 0],
    "3-Russet": [0, 255, 0],
    "label": [255, 255, 127],
    "0-apple": [170, 255, 255],
    "2-Puncture": [255, 170, 255],
    "apple_health": [170, 255, 255],
    "apple_core_rot": [255, 170, 255],
    "0": [255, 0, 0],
    "1": [0, 255, 0],
    "2": [255, 255, 0],
}

# 兜底色板：以上两级都未覆盖的类别按出现顺序取色
LABEL_COLORS = [
    [0, 255, 16], [255, 0, 0], [0, 128, 255], [255, 255, 0],
    [255, 0, 255], [0, 255, 255], [255, 128, 0], [128, 0, 255],
    [0, 255, 128], [255, 64, 64], [64, 64, 255], [128, 255, 0],
    [255, 0, 128], [0, 192, 192], [192, 192, 0], [160, 82, 45],
]

# 等比判定容差：两张尺寸的宽高比相对差不超过该比例即视为等比缩放
UNIFORM_TOL = 0.01
# 顶点偏差容差（像素）
VERIFY_TOL = 1.0

# ==================== 配置区（直接在这里修改） ====================
IMAGES_DIR = ""        # 图片目录（用于 imagePath 与尺寸校正）；留空表示与 JSON 同目录
JSON_DIR = ""          # ISAT JSON 输入目录；留空表示与图片同目录
OUT_DIR = ""           # labelImg JSON 输出目录；留空表示写到输入 JSON 旁边
CLASSES = ""           # 类别映射：逗号分隔（按 ID 顺序，如 "0-apple,2-Puncture"）或 classes.txt 路径
OVERWRITE = False      # True: 覆盖已存在的输出文件；False: 跳过
# ================================================================


def _natural_key(name):
    """自然排序键：把数字段转成整数，使 "2-x" 排在 "10-x" 之前。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _flatten_numbers(value):
    """递归展开嵌套列表里的所有数字，返回一维 float 列表。"""
    nums = []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        for item in value:
            nums.extend(_flatten_numbers(item))
    return nums


def _to_points(nums):
    """把一维数字列表按 (x, y) 成对切成 [[x, y], ...]；数量不足或非偶数返回 None。"""
    if len(nums) < 4 or len(nums) % 2 != 0:
        return None
    return [[nums[i], nums[i + 1]] for i in range(0, len(nums), 2)]


def _shape_type_of(points):
    """按顶点数判定形状类型：2 点视为矩形框，>= 3 点视为多边形。"""
    return "rectangle" if len(points) == 2 else "polygon"


def read_image_size(path):
    """读取图片显示尺寸 (width, height)；按 EXIF 方向旋转后再取，避免宽高对调。"""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def parse_classes(classes_arg):
    """解析类别映射，返回 {id 字符串: 类别名}。

    支持三种写法：
        - 逗号分隔的类别名列表（下标即 ID）: "0-apple,1-LightBruise"
        - 显式 ID→名（左侧为纯数字才按此解析）: "0:0-apple,1:1-LightBruise"
        - classes.txt 路径（每行一个类别名）
    留空返回空映射（纯数字类别将原样保留）。
    """
    if not classes_arg:
        return {}
    p = Path(classes_arg)
    if p.is_file():
        tokens = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        tokens = [x.strip() for x in classes_arg.split(",") if x.strip()]

    mapping = {}
    for index, token in enumerate(tokens):
        if ":" in token:
            head, _, tail = token.partition(":")
            if head.strip().isdigit() and tail.strip():
                mapping[head.strip()] = tail.strip()
                continue
        mapping[str(index)] = token
    return mapping


def map_category(raw, id_to_name):
    """把 ISAT 的 category 映射成类别名；无法映射时原样返回。"""
    name = (raw if isinstance(raw, str) else str(raw)).strip()
    if not name:
        return ""
    key = name
    try:
        key = str(int(float(name)))
    except ValueError:
        pass
    if key in id_to_name:
        return id_to_name[key]
    return name


def _normalize_shape(raw_shape, id_to_name):
    """把单条原始标注统一成中间结构；无法识别返回 None。

    中间结构: {"label", "points", "shape_type", "group_id", "description", "flags", "label_color"}
    """
    if not isinstance(raw_shape, dict):
        return None

    points = None
    label = ""

    if "points" in raw_shape:
        # labelImg / X-AnyLabeling 输入
        label = (raw_shape.get("label") or "").strip()
        pts = _to_points(_flatten_numbers(raw_shape.get("points")))
        if pts is None or len(pts) < 2:
            return None
        points = pts
    else:
        # ISAT 输入
        label = map_category(raw_shape.get("category", ""), id_to_name)
        seg = raw_shape.get("segmentation")
        if seg:
            points = _to_points(_flatten_numbers(seg))
        if points is None or len(points) < 2:
            bbox = raw_shape.get("bbox")
            if bbox:
                points = _to_points(_flatten_numbers(bbox))
        if points is None or len(points) < 2:
            return None
        if not label:
            return None

    shape_type = (raw_shape.get("shape_type") or "").strip() if "points" in raw_shape else ""
    if shape_type not in ("rectangle", "polygon", "circle", "line", "point"):
        shape_type = _shape_type_of(points)

    color = None
    other = raw_shape.get("other_data")
    if isinstance(other, dict):
        raw_color = other.get("label_color")
        if isinstance(raw_color, (list, tuple)) and len(raw_color) == 3:
            try:
                color = [int(v) for v in raw_color]
            except (TypeError, ValueError):
                color = None

    if "points" in raw_shape:
        # labelImg 输入：description 原样保留（模板实测存在 null 值，不可替换成 ""）
        description = raw_shape.get("description")
    else:
        # ISAT 输入：用 note，缺省为空串
        description = raw_shape.get("note") or TEMPLATE_DESCRIPTION

    flags = raw_shape.get("flags")
    if not isinstance(flags, dict):
        flags = {}

    group_id = raw_shape.get("group_id") if "points" in raw_shape else None

    return {
        "label": label,
        "points": _round_points(points),
        "shape_type": shape_type,
        "group_id": group_id,
        "description": description,
        "flags": flags,
        "label_color": color,
    }


def parse_annotation(path: Path, id_to_name):
    """解析单个标注 JSON，返回 (kind, image_name, width, height, meta, shapes)。

    kind 为 "labelimg"（含 shapes 字段）或 "isat"；shapes 为中间结构列表。
    meta 保存 labelImg 输入的元信息（version / lastEditTime / lastEditUser /
    flags / isLabel / flowVer / ifEncrypt / imageData），供原样回写。
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层不是对象")

    if "shapes" in data:
        image_name = str(data.get("imagePath") or "").strip()
        width = data.get("imageWidth")
        height = data.get("imageHeight")
        raw_shapes = data.get("shapes") or []
        meta = {
            "version": data.get("version", TEMPLATE_VERSION),
            "lastEditTime": data.get("lastEditTime"),
            "lastEditUser": data.get("lastEditUser"),
            "flags": data.get("flags") if isinstance(data.get("flags"), dict) else {},
            "isLabel": data.get("isLabel", TEMPLATE_IS_LABEL),
            "flowVer": data.get("flowVer", TEMPLATE_FLOW_VER),
            "ifEncrypt": data.get("ifEncrypt", TEMPLATE_IF_ENCRYPT),
            "imageData": data.get("imageData", TEMPLATE_IMAGE_DATA),
        }
        kind = "labelimg"
        # 记录 ifEncrypt 是否存在：模板实测有两套字段集（49 个含 / 20 个不含），
        # 回写时须保持原样，才能做到与原文件逐字节一致。
        meta["hasIfEncrypt"] = "ifEncrypt" in data
    else:
        info = data.get("info") or {}
        image_name = str(info.get("name") or "").strip()
        width = info.get("width")
        height = info.get("height")
        raw_shapes = data.get("objects") or []
        meta = None
        kind = "isat"

    try:
        width = int(float(width)) if width is not None else None
        height = int(float(height)) if height is not None else None
    except (TypeError, ValueError):
        width = height = None

    shapes = []
    for raw in raw_shapes:
        shape = _normalize_shape(raw, id_to_name)
        if shape is not None:
            shapes.append(shape)
    return kind, image_name, width, height, meta, shapes


def _scale_points(points, sx, sy):
    """按比例缩放顶点并保留固定小数位，避免浮点尾数噪声。"""
    return _round_points([[x * sx, y * sy] for x, y in points])


def _round_points(points):
    """顶点统一保留 POINT_DECIMALS 位小数；整数值补 .0，与模板一致（模板无裸整数顶点）。"""
    out = []
    for x, y in points:
        pair = []
        for v in (x, y):
            f = round(float(v), POINT_DECIMALS)
            # 模板中小数点后非零才保留，但恒为 float 类型
            pair.append(f)
        out.append(pair)
    return out


def assign_colors(labels):
    """按「模板实测色 → isat.yaml 声明色 → 兜底色板」三级优先为类别分配显示色。

    模板中 2-Puncture=[0,255,16]、3-Russet=[255,255,24] 是标注工具实测值，必须
    优先命中，否则单类别输出会与模板不一致。ISAT 的 isat.yaml 则提供了其余类别的
    预期色。返回 {类别名: [r, g, b]}。
    """
    color_map = {}
    used = []
    for name in labels:
        if name in TEMPLATE_COLORS:
            color = TEMPLATE_COLORS[name]
        elif name in YAML_COLORS:
            color = YAML_COLORS[name]
        else:
            color = None
        if color is not None:
            color_map[name] = list(color)
            if color not in used:
                used.append(list(color))
    for name in labels:
        if name in color_map:
            continue
        # 避开已被占用的颜色，保证同类同色、异类异色
        for candidate in LABEL_COLORS:
            if candidate not in used:
                color_map[name] = list(candidate)
                used.append(list(candidate))
                break
        else:
            color_map[name] = list(LABEL_COLORS[len(color_map) % len(LABEL_COLORS)])
    return color_map


def build_document(meta, image_name, width, height, shapes, color_map, edit_time=None,
                   edit_user=None):
    """按模板字段与顺序组装 labelImg JSON 文档。"""
    if meta:
        version = meta.get("version", TEMPLATE_VERSION)
        last_edit_time = meta.get("lastEditTime") or edit_time
        last_edit_user = meta.get("lastEditUser")
        if last_edit_user is None:
            last_edit_user = edit_user if edit_user is not None else TEMPLATE_EDIT_USER
        flags = meta.get("flags", TEMPLATE_FLAGS)
        is_label = meta.get("isLabel", TEMPLATE_IS_LABEL)
        flow_ver = meta.get("flowVer", TEMPLATE_FLOW_VER)
        if_encrypt = meta.get("ifEncrypt", TEMPLATE_IF_ENCRYPT)
        image_data = meta.get("imageData", TEMPLATE_IMAGE_DATA)
        # 模板两套字段集：仅当输入含 ifEncrypt 时输出，保证回写逐字节一致
        has_if_encrypt = bool(meta.get("hasIfEncrypt"))
    else:
        version = TEMPLATE_VERSION
        last_edit_time = edit_time
        last_edit_user = edit_user if edit_user is not None else TEMPLATE_EDIT_USER
        flags = TEMPLATE_FLAGS
        is_label = TEMPLATE_IS_LABEL
        flow_ver = TEMPLATE_FLOW_VER
        if_encrypt = TEMPLATE_IF_ENCRYPT
        image_data = TEMPLATE_IMAGE_DATA
        # ISAT 输入：按用户指定的模板（612.json）输出，含 ifEncrypt
        has_if_encrypt = TEMPLATE_HAS_IF_ENCRYPT

    out_shapes = []
    for shape in shapes:
        color = shape.get("label_color") or color_map.get(shape["label"]) or LABEL_COLORS[0]
        out_shapes.append({
            "other_data": {"label_color": list(color)},
            "label": shape["label"],
            "points": shape["points"],
            "group_id": shape["group_id"],
            "description": shape["description"],
            "shape_type": shape["shape_type"],
            "flags": shape["flags"],
        })

    doc = {
        "version": version,
        "lastEditTime": last_edit_time,
        "lastEditUser": last_edit_user,
        "flags": flags,
        "imagePath": image_name,
        "imageHeight": height,
        "imageWidth": width,
        "isLabel": is_label,
        "flowVer": flow_ver,
    }
    if has_if_encrypt:
        doc["ifEncrypt"] = if_encrypt
    doc["shapes"] = out_shapes
    doc["imageData"] = image_data
    return doc


def write_document(doc, dst: Path):
    """写出 JSON；与模板排版一致：缩进 2 空格、CRLF 换行、文件末尾无空行。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    dst.write_text(text, encoding="utf-8", newline="\r\n")


def verify_written(dst: Path, expected_shapes, expected_size):
    """读回写出的文件，逐框校验顶点与尺寸，返回 (matched, total, max_err, details)。"""
    details = []
    try:
        data = json.loads(dst.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return 0, len(expected_shapes), float("inf"), [f"读回失败：{exc}"]

    total = len(expected_shapes)
    got_shapes = data.get("shapes") or []
    if len(got_shapes) != total:
        details.append(f"框数不一致：写回 {len(got_shapes)} 个，预期 {total} 个")

    if expected_size and (data.get("imageWidth"), data.get("imageHeight")) != (
            int(expected_size[0]), int(expected_size[1])):
        details.append(
            f"尺寸不一致：写回 {data.get('imageWidth')}x{data.get('imageHeight')}，"
            f"预期 {int(expected_size[0])}x{int(expected_size[1])}"
        )

    matched = 0
    max_err = 0.0
    for idx, (shape, got) in enumerate(zip(expected_shapes, got_shapes), 1):
        try:
            if got.get("label") != shape["label"]:
                details.append(f"第 {idx} 框：类别不一致（{got.get('label')} != {shape['label']}）")
                continue
            got_points = got.get("points") or []
            src_points = shape["points"]
            if len(got_points) != len(src_points):
                details.append(f"第 {idx} 框：顶点数不一致（{len(got_points)} != {len(src_points)}）")
                continue
            err = 0.0
            for (gx, gy), (sx, sy) in zip(got_points, src_points):
                err = max(err, abs(float(gx) - float(sx)), abs(float(gy) - float(sy)))
        except (TypeError, ValueError, IndexError):
            details.append(f"第 {idx} 框：无法解析")
            continue
        max_err = max(max_err, err)
        if err <= VERIFY_TOL:
            matched += 1
        else:
            details.append(f"第 {idx} 框：顶点偏差 {err:.2f}px")
    return matched, total, max_err, details


def collect_images(images_dir: Path):
    """收集图片，返回 {stem: path}。"""
    return {
        p.stem: p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    }


def convert(json_dir, images_dir=None, out_dir=None, classes=None, overwrite=False,
            log=print, progress=None, preview=None, edit_user=None):
    """把 json_dir 下的标注批量转成 labelImg JSON。

    参数：
        json_dir   : 标注 JSON 输入目录（必填）
        images_dir : 图片目录；留空则在 json_dir 内查找图片
        out_dir    : 输出目录；留空写到输入 JSON 旁边
        classes    : 类别映射（逗号分隔 / ID:名 / classes.txt 路径），留空自动跳过映射
        overwrite  : 是否覆盖已存在的输出文件
        log        : 日志回调 log(str)
        progress   : 进度回调 progress(当前, 总数)
        preview    : 预览回调 preview(图片路径, shapes)，仅在找到图片时调用
        edit_user  : 写入 lastEditUser 的标注人；留空则为空串（ISAT 无此信息）

    返回统计字典：ok / skipped / fail / verify_bad / corrected / out_dir / stems
    """
    json_dir = Path(json_dir).expanduser()
    stats = {
        "ok": 0, "skipped": 0, "fail": 0, "verify_bad": 0, "corrected": 0,
        "out_dir": None, "stems": set(),
    }
    if not json_dir.is_dir():
        log(f"标注目录不存在：{json_dir}")
        return stats

    images_root = Path(images_dir).expanduser() if images_dir else json_dir
    images = collect_images(images_root) if images_root.is_dir() else {}

    out_root = Path(out_dir).expanduser() if out_dir else json_dir
    stats["out_dir"] = out_root
    verify_dir = out_root / "verify_failed"

    # 安全护栏：输出目录与输入目录相同会就地覆盖源标注，需显式确认
    same_dir = False
    try:
        same_dir = out_root.resolve() == json_dir.resolve()
    except OSError:
        same_dir = False
    if same_dir:
        log("[警告] 输出目录与输入标注目录相同，将就地覆盖源 JSON；"
            "如需保留原始标注，请单独指定输出目录。")

    json_files = sorted(
        (p for p in json_dir.rglob("*") if p.is_file() and p.suffix.upper() == ".JSON"
         and p.parent != verify_dir and p.parent != out_root / "verify_failed"),
        key=lambda p: _natural_key(str(p)),
    )
    if not json_files:
        log("没有找到标注 JSON 文件。")
        return stats

    id_to_name = parse_classes(classes)

    # 第一遍：解析全部标注，并收集类别名以统一分配显示色
    parsed = []
    labels = []
    for path in json_files:
        try:
            parsed.append((path, *parse_annotation(path, id_to_name)))
        except Exception as exc:  # noqa: BLE001
            log(f"[跳过] JSON 解析失败 {path.name}：{exc}")
            stats["fail"] += 1
    if not parsed:
        log("所有标注文件解析失败。")
        return stats

    for _, _, _, _, _, _, shapes in parsed:
        for shape in shapes:
            if shape["label"] and shape["label"] not in labels:
                labels.append(shape["label"])
    labels.sort(key=_natural_key)
    color_map = assign_colors(labels)

    edit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = len(parsed)
    for index, (path, kind, image_name, width, height, meta, shapes) in enumerate(parsed, 1):
        if progress:
            progress(index, total)
        stats["stems"].add(path.stem)

        # 空标注（shapes/objects 为空列表）也按模板写出空 shapes，保证标注集完整、
        # 可无损往返；只有解析失败才计为 fail。
        img_path = images.get(path.stem)
        if img_path is None and image_name:
            img_path = images.get(Path(image_name).stem)

        declared = (int(width), int(height)) if width and height else None
        actual = None
        if img_path is not None:
            try:
                actual = read_image_size(img_path)
                actual = (int(actual[0]), int(actual[1]))
            except Exception as exc:  # noqa: BLE001
                log(f"[警告] 无法读取图片尺寸 {img_path.name}：{exc}")

        # 决定顶点所在的坐标框架
        frame = declared or actual
        if frame is None:
            log(f"[失败] {path.name}：缺少尺寸信息（标注未声明且未找到图片）")
            stats["fail"] += 1
            continue

        frame_ok = True
        scale_notes = []
        if declared and actual and declared != actual:
            sx = actual[0] / declared[0]
            sy = actual[1] / declared[1]
            if abs(sx - sy) <= UNIFORM_TOL * max(sx, sy):
                shapes = [dict(s, points=_scale_points(s["points"], sx, sy)) for s in shapes]
                frame = actual
                stats["corrected"] += 1
                log(f"[已校正] {path.name}：标注尺寸 {declared[0]}x{declared[1]} 与图片 "
                    f"{actual[0]}x{actual[1]} 不一致，按等比 {sx:.4f} 缩放顶点并采用图片尺寸")
            else:
                frame_ok = False
                sx_txt = declared[0] / declared[1]
                sy_txt = actual[0] / actual[1]
                scale_notes.append(
                    f"尺寸不匹配且非等比：标注 {declared[0]}x{declared[1]}（宽高比 {sx_txt:.3f}）"
                    f" vs 图片 {actual[0]}x{actual[1]}（宽高比 {sy_txt:.3f}）"
                )
                log(f"[验证异常] {path.name}：{scale_notes[0]}（无法判定缩放方向，已隔离）")
        elif actual and not declared:
            frame = actual
            log(f"[提示] {path.name}：标注未声明尺寸，采用图片尺寸 {actual[0]}x{actual[1]}")

        if img_path is not None:
            resolved_name = img_path.name
        elif image_name:
            resolved_name = Path(image_name).name
        else:
            resolved_name = path.stem

        doc = build_document(meta, resolved_name, frame[0], frame[1], shapes, color_map, edit_time,
                             edit_user)

        dst_name = path.stem + ".json"
        dst = (verify_dir if not frame_ok else out_root) / dst_name
        if dst.exists() and not overwrite and dst.parent == out_root:
            log(f"[跳过] 输出已存在（加 --overwrite 覆盖）：{dst}")
            stats["skipped"] += 1
            continue

        try:
            write_document(doc, dst)
        except Exception as exc:  # noqa: BLE001
            log(f"[失败] 写出失败 {dst}：{exc}")
            stats["fail"] += 1
            continue

        # 写后校验：读回文件，逐框比对顶点与尺寸
        expected = [
            {"label": s["label"], "points": s["points"]} for s in shapes
        ]
        matched, count, max_err, details = verify_written(dst, expected, frame)
        if frame_ok and not details:
            stats["ok"] += 1
            log(f"[成功] {path.name} -> {dst.name}（{len(shapes)} 个标注，"
                f"{frame[0]}x{frame[1]}，校验 {matched}/{count} 通过，最大偏差 {max_err:.2f}px）")
            if preview and img_path is not None:
                preview(img_path, shapes)
        else:
            stats["verify_bad"] += 1
            if not details:
                details = scale_notes
            if dst.parent != verify_dir:
                verify_dir.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(dst), str(verify_dir / dst_name))
                    dst = verify_dir / dst_name
                except OSError as exc:
                    log(f"[警告] 隔离失败：{exc}")
            log(f"[验证异常] {path.name}：{'; '.join(details) or '尺寸无法确定'}")
            log(f"          已隔离到: {dst}（未写入正常输出）")

    log(f"类别映射（{len(color_map)} 类）：{list(color_map)}" if color_map else "类别映射：无（原样保留）")
    log(f"\n完成：成功 {stats['ok']} 个，跳过 {stats['skipped']} 个，失败 {stats['fail']} 个，"
        f"尺寸校正 {stats['corrected']} 个，验证异常 {stats['verify_bad']} 个。")
    if stats["verify_bad"]:
        log(f"异常标注已隔离到: {verify_dir}（未写入正常输出）。")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ISAT JSON 标注 → labelImg JSON 标注（严格按 labelImg 模板输出）")
    parser.add_argument("--images", "-i", default=IMAGES_DIR,
                        help="图片目录（用于 imagePath 与尺寸校正）；留空表示与 JSON 同目录")
    parser.add_argument("--json", "-j", default=JSON_DIR,
                        help="标注 JSON 输入目录；留空表示与图片同目录")
    parser.add_argument("--out", "-o", default=OUT_DIR,
                        help="labelImg JSON 输出目录；留空表示写到输入 JSON 旁边")
    parser.add_argument("--classes", "-c", default=CLASSES,
                        help="类别映射：逗号分隔（按 ID 顺序）/ \"ID:名\" / classes.txt 路径；留空原样保留")
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE,
                        help="覆盖已存在的输出文件（默认跳过）")
    parser.add_argument("--user", "-u", default=None,
                        help="写入 lastEditUser 的标注人；留空则为空串（ISAT 无此信息）")
    args = parser.parse_args()

    images_arg = args.images
    json_arg = args.json or args.images
    if not json_arg:
        parser.error("请用 --json 指定标注目录，或用 --images 指定图片目录（标注与其同目录）")

    def log(msg):
        print(msg, flush=True)

    try:
        stats = convert(
            json_dir=json_arg,
            images_dir=images_arg,
            out_dir=args.out,
            classes=args.classes,
            overwrite=args.overwrite,
            log=log,
            edit_user=args.user,
        )
    except KeyboardInterrupt:
        print("\n[中断] 用户取消。", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 转换失败：{exc}", file=sys.stderr)
        sys.exit(1)

    if stats["fail"]:
        sys.exit(1)
    if stats["verify_bad"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
