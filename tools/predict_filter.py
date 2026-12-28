"""模型预测筛选工具：导入一个模型，对图片批量推理，按置信度筛选命中图片。

与前端模块 `QT/modules/predict_filter.py` 对应，逻辑保持一致（前端复用本文件的
`filter_images()` 核心）。

依赖 ultralytics（模型推理）。

支持：
    - 递归收集图片（与 predict_labels 相同的 SUPPORTED_EXTS 与 find_images 逻辑）
    - 逐图用 ultralytics YOLO 推理（conf=0.001 取全部框），取该图所有框的最大置信度
      作为「代表值」（无框则代表值 = 0）
    - 用代表值与阈值按「大于 / 小于 / 等于 / 区间内 / 区间外」比较；等于用
      abs(value - threshold) < 1e-3；区间比较引入第二个阈值 conf2，边界自动按
      lo=min(conf, conf2)、hi=max(conf, conf2) 归一化（between: lo < value < hi；
      outside: value < lo or value > hi），避免阈值填反导致空集或全命中
    - 命中的图片按「复制」或「移动」输出到输出目录；同名冲突自动加 `_1`、`_2` 后缀；
      移动模式下源即目标文件时跳过

用法:
    # 复制所有最大置信度 > 0.5 的图片
    python tools/predict_filter.py -m ./best.pt -i ./images -o ./out --conf 0.5 --compare greater --mode copy

    # 移动所有最大置信度 < 0.25 的图片
    python tools/predict_filter.py -m ./best.pt -i ./images -o ./out --conf 0.25 --compare less --mode move

    # 复制所有最大置信度落在 0.5 ~ 0.8 区间内的图片
    python tools/predict_filter.py -m ./best.pt -i ./images -o ./out --conf 0.5 --conf2 0.8 --compare between --mode copy

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、模型加载失败、推理异常）
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断
"""

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

# tools 目录（本文件所在目录）
TOOLS_DIR = Path(__file__).resolve().parent

_PREDICT_LABELS = None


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

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# ==================== 配置区（直接在这里修改） ====================
MODEL_PATH = ""     # 模型文件路径（.pt 等）
IMAGES_DIR = ""     # 待筛选图片目录
OUT_DIR = ""        # 命中图片输出目录
CONF = 0.25         # 置信度阈值
CONF2 = 0.75        # 第二置信度阈值（区间比较用）
COMPARE = "greater"  # greater（大于）/ less（小于）/ equal（等于）/ between（区间内）/ outside（区间外）
MODE = "copy"       # copy（复制）/ move（移动）
STRETCH = False      # 直接拉伸到 320×320（适配非 letterbox 模型）
TARGET_CLASS = ""   # 目标类别编号或名称（空字符串 = 全部类别）
# ================================================================


def load_model(model_path):
    """加载 ultralytics YOLO 模型。"""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"缺少 ultralytics 依赖：{exc}") from exc
    return YOLO(model_path)


def find_images(images_dir):
    """递归收集图片，返回排序后的列表。"""
    images_dir = Path(images_dir).expanduser()
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    )


def _max_confidence(model, img_path, stretch=False, target_class=None):
    """返回单张图片目标类别（或全部类别）框的最大置信度；无框返回 0.0。

    stretch=True 时走直接拉伸预处理（适配非 letterbox 模型）。
    target_class 为 None 或空字符串时取全部框最大置信度（行为与现状一致）；
    否则仅取该类别框的最大置信度（数字按 class id 匹配，其余按类别名匹配），无该类别框返回 0.0。
    """
    if stretch:
        result = _get_predict_labels().predict_stretch(model, str(img_path), conf=0.001)
    else:
        result = model(str(img_path), conf=0.001, verbose=False)[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0.0
    conf = boxes.conf
    if conf is None or len(conf) == 0:
        return 0.0

    if target_class is None or target_class == "":
        return float(conf.max())

    cls = boxes.cls
    if cls is None or len(cls) == 0:
        return 0.0

    # 数字字符串按 class id 匹配；其余按类别名反查 id
    if target_class.isdigit():
        mask = cls == int(target_class)
    else:
        class_id = next(
            (k for k, v in result.names.items() if v == target_class), None
        )
        if class_id is None:
            return 0.0
        mask = cls == class_id

    conf = conf[mask]
    return float(conf.max()) if len(conf) else 0.0


def _match(value, threshold, compare, threshold2=None):
    """按比较方式判断是否命中。

    between / outside 使用 lo=min(threshold, threshold2)、hi=max(threshold, threshold2)
    归一化，避免阈值填反导致空集或全命中：
        - between: lo < value < hi（严格区间内）
        - outside: value < lo or value > hi（严格区间外）
    """
    if compare == "greater":
        return value > threshold
    if compare == "less":
        return value < threshold
    if compare == "between":
        lo, hi = min(threshold, threshold2), max(threshold, threshold2)
        return lo < value < hi
    if compare == "outside":
        lo, hi = min(threshold, threshold2), max(threshold, threshold2)
        return value < lo or value > hi
    return abs(value - threshold) < 1e-3  # equal


def _unique_dest(dest):
    """目标同名时自动加 `_1`、`_2` 后缀，返回不冲突的目标路径。"""
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    i = 1
    while True:
        candidate = dest.with_name(f"{stem}_{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def filter_images(model_path, images_dir, out_dir, conf=0.25, conf2=0.75,
                  compare="greater", mode="copy", stretch=False,
                  target_class="", log=print, progress=None):
    """核心：加载模型 → 逐图推理 → 按置信度筛选命中图片。返回统计 dict。

    参数：
        model_path : 模型文件路径（.pt 等）
        images_dir : 待筛选图片目录
        out_dir    : 命中图片输出目录
        conf       : 置信度阈值
        conf2      : 第二置信度阈值（仅 between / outside 区间比较使用）
        compare    : greater（大于）/ less（小于）/ equal（等于）/
                     between（区间内）/ outside（区间外）
        mode       : copy（复制）/ move（移动）
        stretch    : 直接拉伸到 320×320（适配非 letterbox 模型）
        target_class : 目标类别编号或名称（空字符串 = 全部类别）
        log        : 日志回调 log(str)
        progress   : 进度回调 progress(当前, 总数)

    返回：{total, matched, copied, moved, error, matched_list}
    """
    stats = {"total": 0, "matched": 0, "copied": 0, "moved": 0,
             "error": 0, "matched_list": []}

    model = load_model(model_path)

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

    compare_desc = {"greater": "大于", "less": "小于", "equal": "等于",
                    "between": "区间内", "outside": "区间外"}.get(compare, compare)
    mode_desc = {"copy": "复制", "move": "移动"}.get(mode, mode)
    log(f"加载模型：{model_path}")
    log(f"图片 {len(files)} 张，阈值 {conf}，比较方式 {compare_desc}，输出模式 {mode_desc}")
    if target_class:
        log(f"目标类别：{target_class}")
    else:
        log("目标类别：全部类别")
    if stretch:
        log("已开启直接拉伸预处理（imgsz=320，适配非 letterbox 模型）。")

    total = len(files)
    stats["total"] = total
    for i, img_path in enumerate(files):
        if progress:
            progress(i + 1, total)

        try:
            value = _max_confidence(model, img_path, stretch, target_class)
        except Exception as exc:  # noqa: BLE001
            stats["error"] += 1
            log(f"[失败] {img_path.name}：{exc}")
            continue

        if not _match(value, conf, compare, conf2):
            continue

        stats["matched"] += 1
        stats["matched_list"].append(img_path.name)

        dest = out_dir / img_path.name
        try:
            if mode == "move":
                # 移动模式下源即目标文件时跳过（同一路径无可移动内容）
                if img_path.resolve() == dest.resolve():
                    log(f"[跳过] {img_path.name}：源即目标文件。")
                    continue
                dest = _unique_dest(dest)
                shutil.move(str(img_path), str(dest))
                stats["moved"] += 1
            else:
                dest = _unique_dest(dest)
                shutil.copy2(str(img_path), str(dest))
                stats["copied"] += 1
            log(f"[命中] {img_path.name}（代表值 {value:.4f}）→ {dest.name}")
        except Exception as exc:  # noqa: BLE001
            stats["error"] += 1
            log(f"[失败] {img_path.name}：{exc}")

    log(f"\n完成：共 {total} 张，命中 {stats['matched']} 张，"
        f"复制 {stats['copied']} 张，移动 {stats['moved']} 张，失败 {stats['error']} 张。")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="模型预测筛选：按置信度筛选命中图片")
    parser.add_argument("--model", "-m", default=MODEL_PATH, help="模型文件路径（.pt 等）")
    parser.add_argument("--images", "-i", default=IMAGES_DIR, help="待筛选图片目录")
    parser.add_argument("--out", "-o", default=OUT_DIR, help="命中图片输出目录")
    parser.add_argument("--conf", "-c", type=float, default=CONF, help="置信度阈值，默认 0.25")
    parser.add_argument("--conf2", type=float, default=CONF2,
                        help="第二置信度阈值，区间比较用，默认 0.75")
    parser.add_argument("--compare", default=COMPARE,
                        choices=["greater", "less", "equal", "between", "outside"],
                        help="比较方式：greater=大于，less=小于，equal=等于，"
                             "between=区间内，outside=区间外")
    parser.add_argument("--mode", default=MODE,
                        choices=["copy", "move"],
                        help="输出模式：copy=复制，move=移动")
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
        parser.error("请用 --out 指定输出目录。")

    def log(msg):
        print(msg, flush=True)

    try:
        stats = filter_images(
            model_path=args.model,
            images_dir=args.images,
            out_dir=args.out,
            conf=args.conf,
            conf2=args.conf2,
            compare=args.compare,
            mode=args.mode,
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
        print(f"[错误] 预测筛选失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    if stats["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
