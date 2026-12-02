"""
图片提取命令行工具：把一个多层嵌套文件夹里的所有图片提取到目标文件夹。

与前端模块 `QT/modules/extract.py` 对应，逻辑保持一致。

支持：
    - 递归扫描任意层级的子文件夹
    - 扁平输出（默认）或保留子文件夹结构（--keep-structure）
    - 命名冲突处理：rename（默认，自动加序号）/ skip（跳过）/ prefix（加父文件夹名前缀）
    - 顺序重命名（--rename-seq）：按排序后的顺序统一编号（如 img_0001.jpg），
      彻底避免重名冲突，无需关心原始文件名
    - 可选同时提取同名标签（.txt / .json / .xml / .yaml / .csv）
    - 复制（默认）或移动（--move）

用法:
    # 扁平提取所有图片到 out
    python tools/extract_images.py -i ./A -o ./out

    # 保留子文件夹结构并同时提取标签
    python tools/extract_images.py -i ./A -o ./out --keep-structure --with-labels

    # 同名冲突时加父文件夹名前缀，并移动文件
    python tools/extract_images.py -i ./A -o ./out --conflict prefix --move

    # 顺序重命名：按文件名自然排序，编号 img_0001.jpg、img_0002.jpg…
    python tools/extract_images.py -i ./A -o ./out --rename-seq --prefix img_ --width 4 --start 1

    # 顺序重命名：按修改时间排序
    python tools/extract_images.py -i ./A -o ./out --rename-seq --sort mtime

退出码:
    0   = 全部成功（跳过的文件不算失败）
    1   = 有失败：参数/路径错误、未预期异常，或有图片/标签处理失败
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断

错误信息统一写入 stderr，成功摘要仍写入 stdout，方便 `> log.txt` 时只留正常输出。
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

IMAGE_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF", ".GIF", ".HEIC",
}

# 可同时提取的标签文件格式
LABEL_EXTS = (".txt", ".json", ".xml", ".yaml", ".yml", ".csv")


def find_images(src, recursive=True):
    """扫描源目录下的所有图片，返回排序后的列表。"""
    src = Path(src).expanduser()
    it = src.rglob("*") if recursive else src.glob("*")
    return sorted(
        p for p in it
        if p.is_file() and p.suffix.upper() in IMAGE_EXTS
    )


def _natural_key(name):
    """自然排序键：把数字段转成整数，使 "2" 排在 "10" 之前。"""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def find_label_for(img, labels_dir=None, src=None):
    """查找图片对应的标签文件，找不到返回 None。

    查找顺序（严格按此优先级，文件名匹配是最后兜底）：
        1. 与图片同目录、同名的标签文件（images 与 labels 混放）
        2. labels_dir 下按相对路径同名（自 src 起算，即去掉 images 层级）。
           层级越深越优先：labels/x/y/z.txt 优先于 labels/y/z.txt。
        3. labels_dir 下按文件名同名的标签
    """
    img = Path(img).expanduser()

    for ext in LABEL_EXTS:
        sibling = img.with_suffix(ext)
        if sibling.is_file():
            return sibling

    if labels_dir is None:
        return None
    labels_dir = Path(labels_dir).expanduser()

    # 步骤 2 的相对路径候选：从 src 到图片所在目录逐级放宽，最具体优先。
    # 没有 src 时无法定义"相对谁"，直接走文件名兜底。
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

    for rel in rels:
        for ext in LABEL_EXTS:
            cand = labels_dir / rel.with_suffix(ext)
            if cand.is_file():
                return cand

    for ext in LABEL_EXTS:
        cand = labels_dir / (img.stem + ext)
        if cand.is_file():
            return cand
    return None


def _is_inside(child, parent):
    """child 是否位于 parent 内部（不含相等）。"""
    return parent in child.parents


def _existing_stems(dst_dir):
    """dst_dir 下已存在条目的主名（小写）。

    目录也要算进来：目标位置若已有同名目录，shutil.copy2 会把图片拷进该目录
    而不是报错，图片位置与标签路径随之错位，却仍计为成功。
    """
    try:
        return {p.stem.lower() for p in Path(dst_dir).iterdir()}
    except OSError:
        return set()


def _used_stems(cache, dst_dir):
    """取（或首次构建）dst_dir 的主名占用表，预置磁盘上已存在的主名。"""
    key = str(dst_dir)
    used = cache.get(key)
    if used is None:
        used = cache[key] = _existing_stems(dst_dir)
    return used


def unique_name(name, used):
    """为 name 生成不冲突的文件名；冲突按**主名**判定。

    同名不同扩展名（a.jpg / a.png）也算冲突：图片与标签按主名配对，两者都
    保留原名会让两份标签写到同一个 a.txt，前一张的标注被静默覆盖。
    """
    base = Path(name).stem
    suffix = Path(name).suffix
    candidate = base
    i = 1
    while candidate.lower() in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate.lower())
    return f"{candidate}{suffix}"


def resolve_conflict(name, strategy, used, img):
    """按冲突策略返回目标文件名；skip 策略命中同名时返回 None。"""
    if strategy == "skip":
        if Path(name).stem.lower() in used:
            return None
        used.add(Path(name).stem.lower())
        return name
    if strategy == "prefix":
        name = f"{img.parent.name}_{name}"
    return unique_name(name, used)


def _fail(message):
    """把错误信息写入 stderr，避免混进正常输出（stdout 可安全重定向）。"""
    print(message, file=sys.stderr)


class _Stats:
    """提取计数。异常中途退出时也要报出已处理数量，故独立于主循环。"""

    def __init__(self, with_labels):
        self.with_labels = with_labels
        self.ok = self.skip = self.fail = 0
        self.label_ok = self.label_miss = 0

    @property
    def touched(self):
        return bool(self.ok or self.skip or self.fail)

    def partial_text(self):
        text = f"已成功 {self.ok} 张，跳过 {self.skip} 张，失败 {self.fail} 张"
        if self.with_labels:
            text += f"，标签 {self.label_ok} 个，缺标签 {self.label_miss} 张"
        return text

    def summary(self, out):
        text = f"完成：提取 {self.ok} 张，跳过 {self.skip} 张，失败 {self.fail} 张"
        if self.with_labels:
            text += f"，标签 {self.label_ok} 个，缺标签 {self.label_miss} 张"
        return f"\n{text}\n目标文件夹：{out}"


def _extract(args, src, out, images, labels_dir, stats):
    """主循环：逐张提取图片并同步标签，计数写入 stats。"""
    out.mkdir(parents=True, exist_ok=True)
    action = shutil.move if args.move else shutil.copy2
    used_targets = {}
    total = len(images)

    print(f"共找到 {total} 张图片，目标文件夹：{out}")
    for i, img in enumerate(images, 1):
        if args.keep_structure:
            rel = img.relative_to(src)
            dst_dir = out / rel.parent
            dst_dir.mkdir(parents=True, exist_ok=True)
        else:
            dst_dir = out
        used = _used_stems(used_targets, dst_dir)
        name = resolve_conflict(img.name, args.conflict, used, img)

        if name is None:
            stats.skip += 1
            print(f"[{i}/{total}] [跳过] {img.name}（同名已存在）")
            continue

        dst = dst_dir / name
        try:
            action(str(img), str(dst))
        except Exception as exc:  # noqa: BLE001
            stats.fail += 1
            print(f"[{i}/{total}] [失败] {img.name}：{exc}")
            continue

        stats.ok += 1
        # 同步标签
        if args.with_labels:
            lbl = find_label_for(img, labels_dir, src)
            if lbl is not None:
                lbl_dst = dst.with_suffix(lbl.suffix)
                try:
                    shutil.copy2(str(lbl), str(lbl_dst))
                    stats.label_ok += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"        [标签失败] {lbl.name}：{exc}")
            else:
                stats.label_miss += 1

        extra = ""
        if args.keep_structure:
            extra = f"  ←  {img.parent.relative_to(src)}"
        print(f"[{i}/{total}] {img.name} → {name}{extra}")


def _extract_seq(args, src, out, images, labels_dir, stats):
    """顺序重命名提取：按排序后的顺序把图片统一编号到目标文件夹。

    编号格式：{prefix}{序号:0{width}d}{原扩展名}
    这样无论源文件重名多少次，目标文件名都严格递增、绝不冲突。
    标签同步到与图片同名的新主名。
    """
    out.mkdir(parents=True, exist_ok=True)
    action = shutil.move if args.move else shutil.copy2

    # 排序：默认按文件名自然排序，可选按修改时间
    if args.sort == "mtime":
        images = sorted(images, key=lambda p: p.stat().st_mtime)
    else:
        images = sorted(images, key=lambda p: _natural_key(p.name))

    total = len(images)
    print(f"顺序重命名提取：共 {total} 张图片，前缀「{args.prefix or '（无）'}」，"
          f"起始 {args.start}，补零 {args.width} 位，"
          f"排序：{'修改时间' if args.sort == 'mtime' else '文件名'}，"
          f"方式：{'移动' if args.move else '复制'}，目标：{out}")

    for i, img in enumerate(images):
        seq = args.start + i
        new_stem = f"{args.prefix}{seq:0{args.width}d}"
        ext = img.suffix.lower() or ".jpg"
        dst = out / (new_stem + ext)

        # 顺序编号天然唯一，但目标若已有同名条目仍要防覆盖
        if dst.exists() and dst.resolve() != img.resolve():
            stats.skip += 1
            print(f"[{i + 1}/{total}] [跳过] {img.name} → {dst.name}（目标已存在）")
            continue

        try:
            action(str(img), str(dst))
        except Exception as exc:  # noqa: BLE001
            stats.fail += 1
            print(f"[{i + 1}/{total}] [失败] {img.name}：{exc}")
            continue

        stats.ok += 1
        if args.with_labels:
            lbl = find_label_for(img, labels_dir, src)
            if lbl is not None:
                lbl_dst = dst.with_suffix(lbl.suffix)
                try:
                    shutil.copy2(str(lbl), str(lbl_dst))
                    stats.label_ok += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"        [标签失败] {lbl.name}：{exc}")
            else:
                stats.label_miss += 1

        print(f"[{i + 1}/{total}] {img.name} → {dst.name}")


def main():
    parser = argparse.ArgumentParser(
        description="把多层嵌套文件夹里的图片提取到目标文件夹"
    )
    parser.add_argument("--src", "-i", required=True, help="源文件夹（可含多层子文件夹）")
    parser.add_argument("--out", "-o", required=True, help="目标文件夹")
    parser.add_argument("--no-recursive", action="store_true", help="只扫描顶层，不递归子文件夹")
    parser.add_argument("--keep-structure", action="store_true", help="保留子文件夹结构（默认扁平输出）")
    parser.add_argument("--conflict", choices=["rename", "skip", "prefix"], default="rename",
                        help="同名冲突：rename=自动加序号（默认），skip=跳过，prefix=加父文件夹名前缀")
    parser.add_argument("--with-labels", action="store_true", help="同时提取同名标签文件")
    parser.add_argument("--labels", "-l", default="", help="标签目录（留空则只在图片同目录查找）")
    parser.add_argument("--move", action="store_true", help="移动文件（默认复制）")
    parser.add_argument("--rename-seq", action="store_true",
                        help="顺序重命名：按排序后的顺序统一编号（前缀+序号+扩展名），彻底避免重名")
    parser.add_argument("--prefix", default="", help="顺序重命名的前缀（配合 --rename-seq，默认空）")
    parser.add_argument("--width", type=int, default=4,
                        help="顺序重命名的补零位数（配合 --rename-seq，0=纯数字，默认 4）")
    parser.add_argument("--start", type=int, default=1,
                        help="顺序重命名的起始序号（配合 --rename-seq，默认 1）")
    parser.add_argument("--sort", choices=["name", "mtime"], default="name",
                        help="顺序重命名时的排序方式（配合 --rename-seq）：name=文件名自然排序（默认），mtime=修改时间")
    args = parser.parse_args()

    src = Path(args.src).expanduser()
    out = Path(args.out).expanduser()

    if not src.is_dir():
        _fail(f"源文件夹不存在：{src}")
        return 1
    if not str(args.out).strip():
        _fail("请指定目标文件夹。")
        return 1
    if out.resolve() == src.resolve():
        _fail("目标文件夹不能与源文件夹相同。")
        return 1
    if _is_inside(out.resolve(), src.resolve()):
        _fail(f"目标文件夹不能位于源文件夹内部：{out}（会导致重复提取自身产物）")
        return 1
    if out.exists() and not out.is_dir():
        _fail(f"目标路径已存在但不是文件夹：{out}")
        return 1

    images = find_images(src, recursive=not args.no_recursive)
    if not images:
        _fail("源文件夹中没有找到图片。")
        return 1

    labels_dir = None
    if args.with_labels and str(args.labels).strip():
        candidate = Path(args.labels).expanduser()
        if candidate.is_dir():
            labels_dir = candidate
        else:
            # 与前端一致：缺标签目录只是警告，仍在图片同目录查找标签。
            _fail(f"[警告] 标签目录不存在，将只在图片同目录查找标签：{candidate}")

    stats = _Stats(args.with_labels)
    try:
        if args.rename_seq:
            _extract_seq(args, src, out, images, labels_dir, stats)
        else:
            _extract(args, src, out, images, labels_dir, stats)
    except KeyboardInterrupt:
        _fail(f"\n已中断（Ctrl+C）。{stats.partial_text()}，已完成的文件保留在目标文件夹。")
        return 130
    except Exception as exc:  # noqa: BLE001
        _fail(f"提取过程异常终止：{type(exc).__name__}: {exc}")
        if stats.touched:
            _fail(f"已处理：{stats.partial_text()}，已完成的文件保留在目标文件夹。")
        return 1

    print(stats.summary(out))
    if stats.fail:
        _fail(f"有 {stats.fail} 张图片处理失败，详见上方 [失败] 记录。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
