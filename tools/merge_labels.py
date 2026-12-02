"""标注合并工具：把多个标注目录（ISAT / labelImg，文件名相同、内容不同）合并成一个。

场景：同一批图片被两次/多人标注，文件名一模一样、但标注的类别/目标/范围不一致，
需要把两份标注的 shapes 合并到一份里（各目录类别并集，同图 shapes 全部叠加）。

与前端模块 `QT/modules/merge_labels.py` 对应（前端复用本文件的 merge() 核心）。

复用 tools/label_convert.py 的 reader（isat / labelimg）与 writer，把每个目录都
解析为统一 IR 后按文件 stem 合并。

用法:
    # 两个 ISAT 目录合并，输出 ISAT
    python tools/merge_labels.py -i ./isat -i ./lunkuo/isat -o ./merged --format isat

    # 一个 ISAT + 一个 labelImg 目录合并，输出 labelImg
    python tools/merge_labels.py -i ./isat -i ./label -o ./merged --format labelimg

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、解析失败）
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断
"""

import argparse
import sys
from pathlib import Path

import importlib.util

TOOLS_DIR = Path(__file__).resolve().parent


def _load_label_convert():
    path = TOOLS_DIR / "label_convert.py"
    spec = importlib.util.spec_from_file_location("tools_label_convert", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detect_reader(dir_path, log=print):
    """自动识别目录内标注格式，返回 (reader, fmt_name)。

    扫描目录下第一个 .json，含 shapes → labelImg，含 objects → ISAT。
    无 .json → 视为空目录返回 None。
    """
    dir_path = Path(dir_path).expanduser()
    lc = _load_label_convert()
    json_files = list(dir_path.rglob("*.json")) if dir_path.is_dir() else []
    if not json_files:
        return None, ""
    import json as _json
    for jp in json_files:
        if jp.name == "isat.yaml" or jp.suffix.lower() != ".json":
            continue
        try:
            data = _json.loads(jp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if "shapes" in data:
            return lc.read_labelimg, "labelImg"
        if "objects" in data:
            return lc.read_isat, "ISAT"
    return None, ""


def merge(inputs, out_path, out_fmt="isat", images_dir=None, classes=None,
          log=print, progress=None):
    """合并多个标注目录。inputs 为目录路径列表。返回合并后的 IR。

    合并规则：
        - 按 file_name 的 stem 分组；同图的所有 shapes 拼接（保序）。
        - 尺寸取第一个非空尺寸；若同名图尺寸不一致，以首个为准并告警。
        - 目录之间文件名不重叠的图，原样保留（并集）。
    """
    lc = _load_label_convert()
    out_path = Path(out_path).expanduser()

    merged = {}   # stem -> image dict
    order = []    # stem 出现顺序
    size_conflict = 0

    for inp in inputs:
        inp = Path(inp).expanduser()
        if not inp.is_dir():
            log(f"[跳过] 目录不存在：{inp}")
            continue
        reader, fmt_name = _detect_reader(inp, log)
        if reader is None:
            log(f"[跳过] 未识别到标注（无有效 json）：{inp}")
            continue
        log(f"读取 {fmt_name}：{inp}")
        images = reader(inp, images_dir, log=log)
        for im in images:
            stem = Path(im["file_name"]).stem
            if stem not in merged:
                merged[stem] = {
                    "file_name": im["file_name"],
                    "width": im["width"],
                    "height": im["height"],
                    "shapes": list(im["shapes"]),
                }
                order.append(stem)
            else:
                target = merged[stem]
                # 尺寸一致性
                if (target["width"], target["height"]) != (im["width"], im["height"]):
                    if (target["width"], target["height"]) in ((0, 0), (None, None)):
                        target["width"], target["height"] = im["width"], im["height"]
                    else:
                        size_conflict += 1
                        log(f"[警告] 尺寸不一致（取首个）：{stem} "
                            f"{target['width']}x{target['height']} vs {im['width']}x{im['height']}")
                # 拼 shapes
                target["shapes"].extend(im["shapes"])

    images = [merged[s] for s in order]
    if not images:
        log("没有合并到任何标注。")
        return []

    log(f"合并完成：共 {len(images)} 张图"
        + (f"，{size_conflict} 张尺寸不一致（取首个）" if size_conflict else ""))

    writer = lc.WRITERS.get(out_fmt)
    if writer is None:
        log(f"不支持的输出格式：{out_fmt}")
        return []
    log(f"写出 {lc.FORMATS.get(out_fmt, out_fmt)}：{out_path}")
    writer(images, out_path, classes, log=log)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(
        description="合并多个标注目录（ISAT / labelImg，同名不同内容）")
    parser.add_argument("--input", "-i", action="append", required=True,
                        help="标注目录（可多次指定，如 -i ./isat -i ./lunkuo/isat）")
    parser.add_argument("--output", "-o", required=True, help="输出目录")
    parser.add_argument("--format", "-f", default="isat",
                        choices=["isat", "labelimg", "yolo", "voc", "coco"],
                        help="输出格式，默认 isat")
    parser.add_argument("--images", default="", help="图片目录（可选，尺寸回退用）")
    parser.add_argument("--classes", "-c", default="", help="类别：逗号分隔或 classes.txt 路径")
    args = parser.parse_args()

    def log(msg):
        print(msg, flush=True)

    images = merge(args.input, args.output, out_fmt=args.format,
                   images_dir=args.images or None, classes=args.classes, log=log)
    if not images:
        sys.exit(1)


if __name__ == "__main__":
    main()
