"""
标签筛选命令行工具：按图片清单，把匹配到的标签抽取到空目录。

与前端模块 `QT/modules/label_filter.py` 对应，逻辑保持一致。

支持：
    - 递归扫描图片文件夹（--no-recursive 只扫顶层）
    - 扁平输出（默认）或保留子文件夹结构（--keep-structure）
    标签格式 .txt / .json（同一图片两种都有时全部移动，共用同一主名）
    - 同名标签自动加序号，两份标注都保留
    - 标签是**移动**而非复制，源标签会从标签文件夹消失

用法:
    # 把 images 里所有图片对应的标签抽到 out
    python tools/label_filter.py -i ./images -l ./labels -o ./out

    # 只抽取 .json 标签
    python tools/label_filter.py -i ./images -l ./labels -o ./out --ext json

    # 保留子文件夹结构
    python tools/label_filter.py -i ./images -l ./labels -o ./out --keep-structure

    # 只看图片文件夹顶层
    python tools/label_filter.py -i ./images -l ./labels -o ./out --no-recursive

退出码:
    0   = 全部成功（缺标签的图片不算失败）
    1   = 有失败：参数/路径错误、未预期异常，或有标签移动失败
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断

错误信息统一写入 stderr，成功摘要仍写入 stdout，方便 `> log.txt` 时只留正常输出。
"""

import argparse
import shutil
import sys
from pathlib import Path

IMAGE_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF", ".GIF", ".HEIC",
}

# 标签格式，顺序即优先级：同一张图片同时存在 .txt 与 .json 时按此顺序输出
LABEL_EXTS = (".txt", ".json")


def find_images(src, recursive=True):
    """扫描图片目录下的所有图片，返回排序后的列表。"""
    src = Path(src).expanduser()
    it = src.rglob("*") if recursive else src.glob("*")
    return sorted(
        p for p in it
        if p.is_file() and p.suffix.upper() in IMAGE_EXTS
    )


def _rel_candidates(img, src=None):
    """图片相对 src 的候选路径，最具体（层级最深）优先。"""
    img = Path(img).expanduser()
    rels = []
    if src is not None:
        src = Path(src).expanduser()
        try:
            rels.append(img.relative_to(src))
        except ValueError:
            pass
        for parent in img.parents:
            if parent == src:
                break
            try:
                rel = img.relative_to(parent)
            except ValueError:
                continue
            if len(rel.parts) > 1 and rel not in rels:
                rels.append(rel)
        rels.sort(key=lambda r: len(r.parts), reverse=True)
    return rels


def find_label_in_dir(labels_dir, img, src=None, exts=LABEL_EXTS):
    """只在 labels_dir 内查找图片对应的标签，找不到返回 None。

    优先级（文件名匹配最后兜底）：
        1. 按相对路径同名（自 src 起算），层级越深越优先
        2. 按文件名同名
    """
    img = Path(img).expanduser()
    labels_dir = Path(labels_dir).expanduser()

    for rel in _rel_candidates(img, src):
        for ext in exts:
            cand = labels_dir / rel.with_suffix(ext)
            if cand.is_file():
                return cand

    for ext in exts:
        cand = labels_dir / (img.stem + ext)
        if cand.is_file():
            return cand
    return None


def find_labels_in_dir(labels_dir, img, src=None, exts=LABEL_EXTS):
    """查找图片在 labels_dir 内匹配到的**所有**标签（找不到为空列表）。

    同一候选位置上多种格式全部返回（a.jpg 的 a.txt 与 a.json 都算），
    只有更高优先级的候选命中后才停止。
    """
    img = Path(img).expanduser()
    labels_dir = Path(labels_dir).expanduser()

    for rel in _rel_candidates(img, src):
        hits = [labels_dir / rel.with_suffix(ext) for ext in exts]
        hits = [h for h in hits if h.is_file()]
        if hits:
            return hits

    hits = [labels_dir / (img.stem + ext) for ext in exts]
    return [h for h in hits if h.is_file()]


def label_candidates(labels_dir, img, src=None, exts=LABEL_EXTS):
    """列出图片可能对应的所有标签路径（不论是否存在）。

    与 find_labels_in_dir 的候选顺序一致，供调用方在源标签已被移走后，
    仍能判断出「原本应该匹配到哪些标签」。
    """
    img = Path(img).expanduser()
    labels_dir = Path(labels_dir).expanduser()

    cands = []
    for rel in _rel_candidates(img, src):
        cands.extend(labels_dir / rel.with_suffix(ext) for ext in exts)
    cands.extend(labels_dir / (img.stem + ext) for ext in exts)

    unique, seen = [], set()
    for c in cands:
        key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def unique_name(name, used):
    """为 name 生成不冲突的文件名；冲突按**主名**判定。"""
    base = Path(name).stem
    suffix = Path(name).suffix
    candidate = base
    i = 1
    while candidate.lower() in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate.lower())
    return f"{candidate}{suffix}"


def _existing_stems(dst_dir):
    """dst_dir 下已存在条目的主名（小写），目录也计入。"""
    try:
        return {p.stem.lower() for p in dst_dir.iterdir()}
    except OSError:
        return set()


def _is_inside(child, parent):
    """child 是否位于 parent 内部（不含相等）。"""
    try:
        child, parent = Path(child).resolve(), Path(parent).resolve()
    except OSError:
        return False
    return child != parent and parent in child.parents


def _fail(message):
    """把错误信息写入 stderr，避免混进正常输出（stdout 可安全重定向）。"""
    print(message, file=sys.stderr)


class _Stats:
    """筛选计数。异常中途退出时也要报出已处理数量，故独立于主循环。"""

    def __init__(self):
        self.moved = self.missing = self.failed = 0

    @property
    def touched(self):
        return bool(self.moved or self.missing or self.failed)

    def partial_text(self):
        return f"已移动 {self.moved} 个，缺标签 {self.missing} 张，失败 {self.failed} 个"


def _filter(images_dir, labels_dir, out, images, keep_structure, exts, stats):
    """主循环：逐张图片找标签并移动。"""
    total = len(images)
    used_by_dir = {}
    moved_labels = {}
    print(f"共找到 {total} 张图片，目标文件夹：{out}")

    for i, img in enumerate(images, 1):
        found = find_labels_in_dir(labels_dir, img, images_dir, exts)
        if not found:
            # 移动模式下同一标签只能成功一次，后命中的同名图片要说明原因，
            # 否则会被误读成「源数据缺标签」。
            earlier = next(
                (moved_labels[str(c)] for c in
                 label_candidates(labels_dir, img, images_dir, exts)
                 if str(c) in moved_labels),
                None,
            )
            if earlier:
                print(f"[{i}/{total}] [已移走] {img.name} 的标签已为另一张同名图片"
                      f"移动过（作为 {earlier}），源文件不在了")
            else:
                stats.missing += 1
                print(f"[{i}/{total}] [缺标签] {img.name}")
            continue

        if keep_structure:
            dst_dir = out / img.relative_to(images_dir).parent
            dst_dir.mkdir(parents=True, exist_ok=True)
        else:
            dst_dir = out
        key = str(dst_dir)
        if key not in used_by_dir:
            used_by_dir[key] = _existing_stems(dst_dir)
        # 同一张图片的多个标签共用刚申请到的主名，保持与图片的配对关系
        stem = Path(unique_name(found[0].name, used_by_dir[key])).stem
        for lbl in found:
            dst = dst_dir / f"{stem}{lbl.suffix}"

            try:
                shutil.move(str(lbl), str(dst))
            except OSError as exc:
                stats.failed += 1
                print(f"[{i}/{total}] [失败] {lbl.name}：{exc}")
                continue

            stats.moved += 1
            moved_labels[str(lbl)] = dst.name
            extra = ""
            if keep_structure:
                extra = f"  ←  {img.parent.relative_to(images_dir)}"
            print(f"[{i}/{total}] {lbl.name} → {dst.name}{extra}")


def main():
    parser = argparse.ArgumentParser(
        description="按图片清单，把匹配的标签（.txt / .json）移动到空目录"
    )
    parser.add_argument("--images", "-i", required=True, help="图片文件夹")
    parser.add_argument("--labels", "-l", required=True, help="标签文件夹（完整标签所在目录）")
    parser.add_argument("--out", "-o", required=True, help="输出文件夹（必须为空或不存在，标签会从来源移走）")
    parser.add_argument("--no-recursive", action="store_true", help="只扫描图片文件夹顶层")
    parser.add_argument("--keep-structure", action="store_true", help="保留子文件夹结构（默认扁平）")
    parser.add_argument(
        "--ext", action="append", metavar="EXT",
        help="只抽取指定扩展名，可重复（默认 txt 与 json 都抽）：--ext txt --ext json",
    )
    args = parser.parse_args()

    exts = LABEL_EXTS
    if args.ext:
        chosen = []
        for e in args.ext:
            e = e.strip().lower().lstrip(".")
            if not e:
                _fail("--ext 不能为空。")
                return 2
            e = f".{e}"
            if e not in LABEL_EXTS:
                _fail(f"不支持的标签扩展名：{e}（仅支持 {' / '.join(LABEL_EXTS)}）")
                return 2
            if e not in chosen:
                chosen.append(e)
        # 统一按 LABEL_EXTS 的既定顺序，保证前后端与多次运行结果一致
        exts = tuple(e for e in LABEL_EXTS if e in chosen)

    images_dir = Path(args.images).expanduser()
    labels_dir = Path(args.labels).expanduser()
    out = Path(args.out).expanduser()

    if not images_dir.is_dir():
        _fail(f"图片文件夹不存在：{images_dir}")
        return 1
    if not labels_dir.is_dir():
        _fail(f"标签文件夹不存在：{labels_dir}")
        return 1
    if not str(args.out).strip():
        _fail("请指定输出文件夹。")
        return 1
    if out.exists() and not out.is_dir():
        _fail(f"输出路径已存在但不是文件夹：{out}")
        return 1
    if out.exists():
        try:
            entries = list(out.iterdir())
        except OSError as exc:
            _fail(f"无法读取输出文件夹：{exc}")
            return 1
        if entries:
            _fail(f"输出文件夹不是空的：{out}（请选择空文件夹，或先清空）")
            return 1
        if out.resolve() == labels_dir.resolve():
            _fail("输出文件夹不能与标签文件夹相同。")
            return 1
    if _is_inside(out, labels_dir):
        _fail(f"输出文件夹不能位于标签文件夹内部：{out}（下次筛选会把产物当源标签）")
        return 1

    images = find_images(images_dir, recursive=not args.no_recursive)
    if not images:
        _fail("图片文件夹中没有找到图片。")
        return 1

    stats = _Stats()
    try:
        out.mkdir(parents=True, exist_ok=True)
        _filter(images_dir, labels_dir, out, images, args.keep_structure, exts, stats)
    except KeyboardInterrupt:
        _fail(f"\n已中断（Ctrl+C）。{stats.partial_text()}，已移动的标签留在目标文件夹。")
        return 130
    except Exception as exc:  # noqa: BLE001
        _fail(f"筛选过程异常终止：{type(exc).__name__}: {exc}")
        if stats.touched:
            _fail(f"{stats.partial_text()}，已移动的标签留在目标文件夹。")
        return 1

    print(
        f"\n完成：共 {len(images)} 张图片，移动标签 {stats.moved} 个，"
        f"缺标签 {stats.missing} 张，失败 {stats.failed} 个。\n目标文件夹：{out}"
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    sys.exit(main())
