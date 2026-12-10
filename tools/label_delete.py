"""标签类别删除命令行工具：把 YOLO 数据集里指定类别的所有框删除，并重排 class_id。

与前端模块 `QT/modules/label_delete.py` 对应，逻辑保持一致。

删除一个类别后，会正确重排 class_id：
1. 删除所有 class_id == 目标类别的框；
2. 从 classes.txt 删除该类别那一行；
3. 原本在该类别之后的所有类别 id 前移一位，并同步更新所有框的 txt。

用法:
    python tools/label_delete.py -i ./labels --cls 1-LightBruise          # 原地删除
    python tools/label_delete.py -i ./labels -o ./labels_new --cls 1      # 输出到新目录
"""

import argparse
from pathlib import Path


def load_class_names(labels_dir):
    """读取 labels 目录下的 classes.txt，返回类别名列表；不存在返回 []。"""
    classes_txt = Path(labels_dir) / "classes.txt"
    if classes_txt.is_file():
        try:
            return [
                line.strip()
                for line in classes_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            ]
        except OSError:
            return []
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


def remap_id(cls, target_id):
    """删除 target_id 后重排 class_id：> target_id 的类别前移一位。"""
    if cls == target_id:
        return None  # 该框被删除
    if cls > target_id:
        return cls - 1
    return cls


def filter_line(line, target_id):
    """处理一行标签：目标类别的行删除（返回 None），其余重排 id 后返回。"""
    line = line.rstrip("\n")
    stripped = line.strip()
    if not stripped:
        return line
    parts = stripped.split()
    if not parts:
        return line
    try:
        cls = int(parts[0])
    except ValueError:
        return line
    new_cls = remap_id(cls, target_id)
    if new_cls is None:
        return None  # 删除整行
    parts[0] = str(new_cls)
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="删除指定类别的所有框并重排 class_id")
    parser.add_argument("--labels", "-i", required=True, help="labels 目录（含 classes.txt）")
    parser.add_argument("--out", "-o", default="", help="输出目录（不指定则原地修改）")
    parser.add_argument("--cls", required=True, help="要删除的类别（名称或 ID）")
    args = parser.parse_args()

    labels = Path(args.labels).expanduser()
    if not labels.is_dir():
        raise SystemExit(f"labels 目录不存在: {labels}")

    class_names = load_class_names(labels)
    target_id = resolve_cls(args.cls, class_names)
    if target_id is None:
        raise SystemExit(f"无法解析类别：{args.cls!r}（可填数字 ID 或 classes.txt 里的类别名）")

    if class_names and target_id >= len(class_names):
        raise SystemExit(f"类别 ID {target_id} 越界（classes.txt 共 {len(class_names)} 类）")

    if class_names:
        print(f"类别表：{class_names}")
        print(f"待删除类别：{class_names[target_id]}（id={target_id}）")

    files = sorted(p for p in labels.rglob("*")
                   if p.is_file() and p.suffix.lower() == ".txt"
                   and p.name != "classes.txt")
    if not files:
        raise SystemExit("labels 目录中没有找到 .txt 标签文件。")

    out = Path(args.out).expanduser() if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    file_count = 0
    box_count = 0
    for src in files:
        raw = src.read_text(encoding="utf-8", errors="ignore")
        lines = raw.splitlines()
        new_lines = []
        changed = 0
        for line in lines:
            new_line = filter_line(line, target_id)
            if new_line is None:
                changed += 1  # 删除了一行
                continue
            new_lines.append(new_line)
            # 检测 id 重排
            old_parts = line.split()
            if old_parts and new_line.split() and old_parts[0] != new_line.split()[0]:
                changed += 1

        dst = src if out is None else out / src.name
        dst.write_text("\n".join(new_lines) + ("\n" if raw.endswith("\n") else ""),
                       encoding="utf-8")
        file_count += 1
        box_count += changed
        print(f"{src.name}: {changed} 框变更")

    # 更新 classes.txt（删除目标类别）
    if class_names:
        new_names = [n for i, n in enumerate(class_names) if i != target_id]
        classes_out = (out if out is not None else labels) / "classes.txt"
        classes_out.write_text("\n".join(new_names) + ("\n" if new_names else ""),
                               encoding="utf-8")
        print(f"新类别列表：{new_names}")

    print(f"\n完成: 处理 {file_count} 个文件，变更 {box_count} 个框。")
    print(f"类别 {class_names[target_id] if class_names and target_id < len(class_names) else target_id} 已删除。")


if __name__ == "__main__":
    main()
