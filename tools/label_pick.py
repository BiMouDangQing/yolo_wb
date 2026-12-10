"""标签挑选预览命令行工具：筛选出「含有指定类别」的图片。

与前端模块 `QT/modules/label_pick.py` 对应，逻辑保持一致。

扫描 labels 目录下的 YOLO txt，找出含有指定类别的图片，输出一个清单；
可选把这些图片复制到指定目录。

用法:
    python tools/label_pick.py -i ./images -l ./labels --cls 2-Puncture
    python tools/label_pick.py -i ./images -l ./labels --cls 1 -o ./picked --copy
"""

import argparse
import shutil
from pathlib import Path

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}


def load_class_names(labels_dir):
    """读取 labels 目录（或上级）的 classes.txt，返回类别名列表；不存在返回 []。"""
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


def resolve_cls(value, class_names):
    """把输入解析成 class_id：纯数字直接当 ID，否则查类别名列表。失败返回 None。"""
    value = (value or "").strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    if value in class_names:
        return class_names.index(value)
    return None


def has_class(label_path, target_id):
    """判断一个 YOLO txt 是否含有 target_id 类别的框。"""
    try:
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if not parts:
                continue
            try:
                if int(parts[0]) == target_id:
                    return True
            except ValueError:
                continue
    except OSError:
        pass
    return False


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


def main() -> None:
    parser = argparse.ArgumentParser(description="筛选含有指定类别的图片")
    parser.add_argument("--images", "-i", required=True, help="images 目录")
    parser.add_argument("--labels", "-l", default="", help="labels 目录（留空自动检测 images 同级 labels）")
    parser.add_argument("--cls", required=True, help="目标类别（名称或 ID）")
    parser.add_argument("--out", "-o", default="", help="输出目录（可选，配合 --copy 使用）")
    parser.add_argument("--copy", action="store_true", help="把命中的图片复制到 --out")
    args = parser.parse_args()

    images_dir = Path(args.images).expanduser()
    if not images_dir.is_dir():
        raise SystemExit(f"images 目录不存在: {images_dir}")

    labels_dir = Path(args.labels).expanduser() if args.labels else None
    if labels_dir is None:
        candidate = images_dir.parent / "labels"
        labels_dir = candidate if candidate.is_dir() else images_dir
    if not labels_dir.is_dir():
        raise SystemExit(f"labels 目录不存在: {labels_dir}")

    class_names = load_class_names(labels_dir)
    target_id = resolve_cls(args.cls, class_names)
    if target_id is None:
        raise SystemExit(f"无法解析类别：{args.cls!r}（可填数字 ID 或 classes.txt 里的类别名）")

    target_name = class_names[target_id] if class_names and target_id < len(class_names) else str(target_id)
    print(f"类别表：{class_names or '（无 classes.txt）'}")
    print(f"筛选类别：{target_name}（id={target_id}）")

    images = find_images(images_dir)
    if not images:
        raise SystemExit("images 目录中没有找到图片。")

    txt_files = sorted(p for p in labels_dir.rglob("*.txt")
                       if p.is_file() and p.name != "classes.txt")

    hits = []
    for txt in txt_files:
        if has_class(txt, target_id):
            stem = txt.stem
            img = images.get(stem)
            if img is not None:
                hits.append(img)
            else:
                print(f"[警告] 命中但找不到图片：{txt.name}")

    print(f"\n共 {len(txt_files)} 个标签文件，命中 {len(hits)} 张图片。")
    for img in hits:
        print(f"  {img.name}")

    if args.copy and args.out:
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        copied = 0
        for img in hits:
            shutil.copy2(img, out / img.name)
            copied += 1
        print(f"已复制 {copied} 张到：{out}")


if __name__ == "__main__":
    main()
