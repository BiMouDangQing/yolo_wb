"""图片提取模块：把一个多层嵌套文件夹里的所有图片提取到目标文件夹。

支持：
    - 递归扫描任意层级的子文件夹
    - 扁平输出（默认）或保留子文件夹结构
    - 命名冲突处理：rename（自动加序号）/ skip（跳过）/ prefix（加父文件夹名前缀）
    - 可选同时提取同名标签（.txt / .json / .xml / .yaml / .csv）
    - 复制（默认）或移动
"""

import shutil
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules._preview import PreviewBrowser, make_thumb_bgr
from qt_binding import QtCore, QtGui, QtWidgets, Signal

import re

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


def _rel_candidates(img, src=None):
    """图片相对 src 的候选路径，最具体（层级最深）优先。

    没有 src 时无法定义「相对谁」，返回空列表，由调用方走文件名兜底。
    """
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
    """只在 labels_dir 内查找图片对应的标签，不在图片同目录找。

    优先级（文件名匹配最后兜底）：
        1. 按相对路径同名（自 src 起算），层级越深越优先
        2. 按文件名同名
    exts 顺序即格式优先级，命中第一个即返回。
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
    """查找图片在 labels_dir 内匹配到的**所有**标签，返回列表（找不到为空）。

    与 find_label_in_dir 的优先级相同，但同一候选位置上多种格式全部返回：
    a.jpg 同时有 a.txt 与 a.json 时两个都取，不因格式优先级而丢弃其中一个。
    只有更高优先级的候选命中后才停止，避免跨层级混取。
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
    """列出图片在 labels_dir 内可能对应的所有标签路径（不论是否存在）。

    与 find_labels_in_dir 的候选顺序一致，供调用方在源标签已被移走后，
    仍能判断出「原本应该匹配到哪些标签」。
    """
    img = Path(img).expanduser()
    labels_dir = Path(labels_dir).expanduser()

    cands = []
    for rel in _rel_candidates(img, src):
        cands.extend(labels_dir / rel.with_suffix(ext) for ext in exts)
    cands.extend(labels_dir / (img.stem + ext) for ext in exts)

    unique = []
    seen = set()
    for c in cands:
        key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def find_label_for(img, labels_dir=None, src=None, exts=LABEL_EXTS):
    """查找图片对应的标签文件，找不到返回 None。

    查找顺序（严格按此优先级，文件名匹配是最后兜底）：
        1. 与图片同目录、同名的标签文件（images 与 labels 混放）
        2. labels_dir 下按相对路径同名（自 src 起算，即去掉 images 层级）。
           层级越深越优先：labels/x/y/z.txt 优先于 labels/y/z.txt。
        3. labels_dir 下按文件名同名的标签
    exts 可覆盖默认的 LABEL_EXTS（如只认 .txt）。
    """
    img = Path(img).expanduser()

    for ext in exts:
        sibling = img.with_suffix(ext)
        if sibling.is_file():
            return sibling

    if labels_dir is None:
        return None
    return find_label_in_dir(labels_dir, img, src, exts)


def _existing_stems(dst_dir):
    """dst_dir 下已存在条目的主名（小写）。

    目录也要算进来：目标位置若已有同名目录，shutil.copy2 会把图片拷进该目录
    而不是报错，图片位置与标签路径随之错位，却仍计为成功。
    """
    try:
        return {p.stem.lower() for p in dst_dir.iterdir()}
    except OSError:
        return set()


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


def _is_inside(child, parent):
    """child 是否位于 parent 内部（不含相等）。"""
    return parent in child.parents


def _used_stems(cache, dst_dir):
    """取（或首次构建）dst_dir 的主名占用表，预置磁盘上已存在的主名。"""
    key = str(dst_dir)
    used = cache.get(key)
    if used is None:
        used = cache[key] = _existing_stems(dst_dir)
    return used


class ExtractWorker(QtCore.QThread):
    """后台执行图片提取，避免阻塞界面。"""

    log = Signal(str)
    progress = Signal(int, int)        # (当前进度, 总数)
    previews = Signal(object, object)  # (缩略图列表, 文件名列表)
    finished = Signal(int, int, int)   # (成功数, 跳过数, 失败数)

    def __init__(self, src_dir, out_dir, recursive=True, keep_structure=False,
                 conflict="rename", with_labels=False, labels_dir="",
                 move=False, rename_seq=False, prefix="", width=4, start=1,
                 sort_by="name", parent=None):
        super().__init__(parent)
        self.src_dir = src_dir
        self.out_dir = out_dir
        self.recursive = recursive
        self.keep_structure = keep_structure
        self.conflict = conflict
        self.with_labels = with_labels
        self.labels_dir = labels_dir
        self.move = move
        self.rename_seq = rename_seq
        self.prefix = prefix
        self.width = width
        self.start_seq = start
        self.sort_by = sort_by
        self.error_message = ""

    def run(self):
        """后台入口：兜底捕获异常，保证 finished 恰好发出一次。

        finished 一旦漏发，界面按钮会永久禁用、用户得不到任何提示，只能重启
        程序。因此这里用 finally 收敛成唯一发射点；计数放在 self 上，异常
        终止时仍能报出已处理的数量。
        """
        self._ok = self._skip = self._fail = 0
        self.error_message = ""
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001
            self.error_message = f"{type(exc).__name__}: {exc}"
            self.log.emit(f"提取过程异常终止：{self.error_message}")
            if self._ok or self._skip or self._fail:
                self.log.emit(
                    f"已处理：成功 {self._ok} 张，"
                    f"跳过 {self._skip} 张，失败 {self._fail} 张"
                )
        finally:
            self.finished.emit(self._ok, self._skip, self._fail)

    def _run(self):
        src = Path(self.src_dir).expanduser()
        if not src.is_dir():
            self.log.emit(f"源文件夹不存在：{src}")
            return
        if not str(self.out_dir).strip():
            self.log.emit("请指定目标文件夹。")
            return

        out = Path(self.out_dir).expanduser()
        if out.resolve() == src.resolve():
            self.log.emit("目标文件夹不能与源文件夹相同。")
            return
        if _is_inside(out.resolve(), src.resolve()):
            self.log.emit(f"目标文件夹不能位于源文件夹内部：{out}（会导致重复提取自身产物）")
            return

        images = find_images(src, recursive=self.recursive)
        if not images:
            self.log.emit("源文件夹中没有找到图片。")
            return

        labels_dir = None
        if self.with_labels and str(self.labels_dir).strip():
            labels_dir = Path(self.labels_dir).expanduser()
            if not labels_dir.is_dir():
                self.log.emit(f"标签目录不存在（将不提取标签）：{labels_dir}")
                labels_dir = None

        out.mkdir(parents=True, exist_ok=True)
        action = shutil.move if self.move else shutil.copy2

        if self.rename_seq:
            self._run_seq(src, out, images, labels_dir, action)
            return

        self.log.emit(
            f"共找到 {len(images)} 张图片，目标：{out}"
            f"（{'移动' if self.move else '复制'}，"
            f"{'保留结构' if self.keep_structure else '扁平输出'}）"
        )

        used_targets = {}
        ok, skip, fail = self._ok, self._skip, self._fail
        label_ok = label_miss = 0
        thumbs = []
        thumb_labels = []
        total = len(images)

        for i, img in enumerate(images):
            self.progress.emit(i + 1, total)

            if self.keep_structure:
                rel = img.relative_to(src)
                dst_dir = out / rel.parent
                dst_dir.mkdir(parents=True, exist_ok=True)
            else:
                dst_dir = out
            used = _used_stems(used_targets, dst_dir)

            name = resolve_conflict(img.name, self.conflict, used, img)
            if name is None:
                skip += 1
                self._skip = skip
                self.log.emit(f"[{i + 1}/{total}] [跳过] {img.name}（同名已存在）")
                continue

            dst = dst_dir / name
            try:
                action(str(img), str(dst))
            except Exception as exc:  # noqa: BLE001
                fail += 1
                self._fail = fail
                self.log.emit(f"[{i + 1}/{total}] [失败] {img.name}：{exc}")
                continue

            ok += 1
            self._ok = ok
            # 同步标签（主名已在目标文件夹内唯一，标签不会互相覆盖）
            if self.with_labels:
                lbl = find_label_for(img, labels_dir, src)
                if lbl is not None:
                    lbl_dst = dst.with_suffix(lbl.suffix)
                    try:
                        shutil.copy2(str(lbl), str(lbl_dst))
                        label_ok += 1
                    except Exception as exc:  # noqa: BLE001
                        self.log.emit(f"        [标签失败] {lbl.name}：{exc}")
                else:
                    label_miss += 1

            src_hint = ""
            if self.keep_structure:
                try:
                    src_hint = f"  ←  {img.parent.relative_to(src)}"
                except ValueError:
                    src_hint = ""
            self.log.emit(f"[{i + 1}/{total}] {img.name} → {name}{src_hint}")

            if len(thumbs) < 200:
                try:
                    img_bgr = _imread_unicode(dst)
                    if img_bgr is not None:
                        thumb = make_thumb_bgr(img_bgr)
                        thumbs.append(thumb)
                        thumb_labels.append(str(dst))
                except Exception:  # noqa: BLE001
                    pass

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)

        summary = f"\n完成：提取 {ok} 张，跳过 {skip} 张，失败 {fail} 张"
        if self.with_labels:
            summary += f"，标签 {label_ok} 个，缺标签 {label_miss} 张"
        self.log.emit(summary + f"\n目标文件夹：{out}")

    def _run_seq(self, src, out, images, labels_dir, action):
        """顺序重命名提取：按排序后的顺序统一编号，彻底避免重名冲突。"""
        if self.sort_by == "mtime":
            images = sorted(images, key=lambda p: p.stat().st_mtime)
        else:
            images = sorted(images, key=lambda p: _natural_key(p.name))

        total = len(images)
        self.log.emit(
            f"顺序重命名提取：共 {total} 张图片，前缀「{self.prefix or '（无）'}」，"
            f"起始 {self.start_seq}，补零 {self.width} 位，"
            f"排序：{'修改时间' if self.sort_by == 'mtime' else '文件名'}，"
            f"方式：{'移动' if self.move else '复制'}，目标：{out}"
        )

        ok, skip, fail = self._ok, self._skip, self._fail
        label_ok = label_miss = 0
        thumbs = []
        thumb_labels = []

        for i, img in enumerate(images):
            self.progress.emit(i + 1, total)
            seq = self.start_seq + i
            new_stem = f"{self.prefix}{seq:0{self.width}d}"
            ext = img.suffix.lower() or ".jpg"
            dst = out / (new_stem + ext)

            if dst.exists() and dst.resolve() != img.resolve():
                skip += 1
                self._skip = skip
                self.log.emit(f"[{i + 1}/{total}] [跳过] {img.name} → {dst.name}（目标已存在）")
                continue

            try:
                action(str(img), str(dst))
            except Exception as exc:  # noqa: BLE001
                fail += 1
                self._fail = fail
                self.log.emit(f"[{i + 1}/{total}] [失败] {img.name}：{exc}")
                continue

            ok += 1
            self._ok = ok
            if self.with_labels:
                lbl = find_label_for(img, labels_dir, src)
                if lbl is not None:
                    lbl_dst = dst.with_suffix(lbl.suffix)
                    try:
                        shutil.copy2(str(lbl), str(lbl_dst))
                        label_ok += 1
                    except Exception as exc:  # noqa: BLE001
                        self.log.emit(f"        [标签失败] {lbl.name}：{exc}")
                else:
                    label_miss += 1

            self.log.emit(f"[{i + 1}/{total}] {img.name} → {dst.name}")

            if len(thumbs) < 200:
                try:
                    img_bgr = _imread_unicode(dst)
                    if img_bgr is not None:
                        thumb = make_thumb_bgr(img_bgr)
                        thumbs.append(thumb)
                        thumb_labels.append(str(dst))
                except Exception:  # noqa: BLE001
                    pass

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)

        summary = f"\n完成：提取 {ok} 张，跳过 {skip} 张，失败 {fail} 张"
        if self.with_labels:
            summary += f"，标签 {label_ok} 个，缺标签 {label_miss} 张"
        self.log.emit(summary + f"\n目标文件夹：{out}")


def _imread_unicode(path):
    """读取图片（支持中文等非 ASCII 路径）。"""
    import cv2
    import numpy as np

    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class ExtractModule(QtWidgets.QWidget):
    MODULE_TITLE = "图片提取"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "把一个多层嵌套文件夹（A/子文件夹/子文件夹/图片）里的所有图片提取到目标文件夹。\n"
            "默认扁平输出（所有图片铺平到一层），也可保留原有子文件夹结构。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 源文件夹
        src_row = QtWidgets.QHBoxLayout()
        src_row.addWidget(QtWidgets.QLabel("源文件夹:"))
        self.src_edit = QtWidgets.QLineEdit()
        self.src_edit.setPlaceholderText("包含多层子文件夹的文件夹（必填）")
        src_row.addWidget(self.src_edit, 1)
        src_btn = QtWidgets.QPushButton("浏览")
        src_btn.clicked.connect(self._pick_src)
        src_row.addWidget(src_btn)
        layout.addLayout(src_row)

        # 目标文件夹
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("目标文件夹:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("提取到的目标文件夹（必填）")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 标签目录
        lbl_row = QtWidgets.QHBoxLayout()
        lbl_row.addWidget(QtWidgets.QLabel("标签目录:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("勾选「同时提取标签」时使用（可选）")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 参数行 1
        param_row = QtWidgets.QHBoxLayout()
        self.recursive_check = QtWidgets.QCheckBox("递归子文件夹")
        self.recursive_check.setChecked(True)
        param_row.addWidget(self.recursive_check)
        param_row.addSpacing(12)
        self.keep_check = QtWidgets.QCheckBox("保留子文件夹结构")
        self.keep_check.setChecked(False)
        param_row.addWidget(self.keep_check)
        param_row.addSpacing(12)
        self.move_check = QtWidgets.QCheckBox("移动（默认复制）")
        self.move_check.setChecked(False)
        param_row.addWidget(self.move_check)
        param_row.addStretch()
        layout.addLayout(param_row)

        # 参数行 2
        param_row2 = QtWidgets.QHBoxLayout()
        param_row2.addWidget(QtWidgets.QLabel("同名冲突:"))
        self.conflict_combo = QtWidgets.QComboBox()
        self.conflict_combo.addItem("自动加序号（rename）", "rename")
        self.conflict_combo.addItem("跳过（skip）", "skip")
        self.conflict_combo.addItem("加父文件夹名前缀（prefix）", "prefix")
        self.conflict_combo.addItem("顺序重命名（rename-seq）", "rename_seq")
        self.conflict_combo.currentIndexChanged.connect(self._on_conflict_changed)
        param_row2.addWidget(self.conflict_combo)
        param_row2.addSpacing(16)
        self.labels_check = QtWidgets.QCheckBox("同时提取标签")
        self.labels_check.setChecked(False)
        param_row2.addWidget(self.labels_check)
        param_row2.addStretch()
        layout.addLayout(param_row2)

        # 顺序重命名参数（仅 rename_seq 模式启用）
        seq_row = QtWidgets.QHBoxLayout()
        seq_row.addWidget(QtWidgets.QLabel("前缀:"))
        self.seq_prefix_edit = QtWidgets.QLineEdit()
        self.seq_prefix_edit.setPlaceholderText("可选，如 img_")
        self.seq_prefix_edit.setMaximumWidth(120)
        seq_row.addWidget(self.seq_prefix_edit)
        seq_row.addSpacing(12)
        seq_row.addWidget(QtWidgets.QLabel("补零位数:"))
        self.seq_width_spin = QtWidgets.QSpinBox()
        self.seq_width_spin.setRange(0, 8)
        self.seq_width_spin.setValue(4)
        seq_row.addWidget(self.seq_width_spin)
        seq_row.addSpacing(12)
        seq_row.addWidget(QtWidgets.QLabel("起始序号:"))
        self.seq_start_spin = QtWidgets.QSpinBox()
        self.seq_start_spin.setRange(0, 1000000)
        self.seq_start_spin.setValue(1)
        seq_row.addWidget(self.seq_start_spin)
        seq_row.addSpacing(12)
        seq_row.addWidget(QtWidgets.QLabel("排序:"))
        self.seq_sort_combo = QtWidgets.QComboBox()
        self.seq_sort_combo.addItem("文件名", "name")
        self.seq_sort_combo.addItem("修改时间", "mtime")
        seq_row.addWidget(self.seq_sort_combo)
        seq_row.addStretch()
        layout.addLayout(seq_row)
        self.seq_row = seq_row

        # 翻页预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置恢复
        self.history_bar = HistoryBar("extract", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始提取")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.clicked.connect(self._start)
        layout.addWidget(self.start_btn)

        # 日志
        layout.addWidget(QtWidgets.QLabel("日志:"))
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        font = QtGui.QFont("Consolas")
        font.setStyleHint(QtGui.QFont.Monospace)
        self.log_view.setFont(font)
        layout.addWidget(self.log_view)

        self._on_conflict_changed()

    def _on_conflict_changed(self):
        """顺序重命名模式启用/禁用参数行。"""
        is_seq = self.conflict_combo.currentData() == "rename_seq"
        for i in range(self.seq_row.count()):
            w = self.seq_row.itemAt(i).widget()
            if w is not None:
                w.setEnabled(is_seq)

    def _pick_src(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择源文件夹")
        if path:
            self.src_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择目标文件夹")
        if path:
            self.out_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标签目录")
        if path:
            self.labels_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("extract"))

    def _apply_config(self, cfg):
        self.src_edit.setText(cfg.get("src_dir", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.recursive_check.setChecked(bool(cfg.get("recursive", True)))
        self.keep_check.setChecked(bool(cfg.get("keep_structure", False)))
        self.move_check.setChecked(bool(cfg.get("move", False)))
        self.labels_check.setChecked(bool(cfg.get("with_labels", False)))
        conflict = cfg.get("conflict", "rename")
        idx = self.conflict_combo.findData(conflict)
        if idx >= 0:
            self.conflict_combo.setCurrentIndex(idx)
        self.seq_prefix_edit.setText(cfg.get("seq_prefix", ""))
        self.seq_width_spin.setValue(int(cfg.get("seq_width", 4)))
        self.seq_start_spin.setValue(int(cfg.get("seq_start", 1)))
        sidx = self.seq_sort_combo.findData(cfg.get("seq_sort", "name"))
        self.seq_sort_combo.setCurrentIndex(sidx if sidx >= 0 else 0)
        self._on_conflict_changed()

    def _persist_config(self):
        save_config("extract", {
            "src_dir": self.src_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "recursive": self.recursive_check.isChecked(),
            "keep_structure": self.keep_check.isChecked(),
            "move": self.move_check.isChecked(),
            "with_labels": self.labels_check.isChecked(),
            "conflict": self.conflict_combo.currentData(),
            "seq_prefix": self.seq_prefix_edit.text().strip(),
            "seq_width": self.seq_width_spin.value(),
            "seq_start": self.seq_start_spin.value(),
            "seq_sort": self.seq_sort_combo.currentData(),
        })

    def _start(self):
        src_dir = self.src_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not src_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择源文件夹。")
            return
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择目标文件夹。")
            return
        if Path(src_dir).expanduser().resolve() == Path(out_dir).expanduser().resolve():
            QtWidgets.QMessageBox.warning(self, "提示", "目标文件夹不能与源文件夹相同。")
            return
        if _is_inside(Path(out_dir).expanduser().resolve(), Path(src_dir).expanduser().resolve()):
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "目标文件夹不能位于源文件夹内部（会把提取结果再次当作源图片）。"
            )
            return

        self._persist_config()
        self.log_view.clear()
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = ExtractWorker(
            src_dir=src_dir,
            out_dir=out_dir,
            recursive=self.recursive_check.isChecked(),
            keep_structure=self.keep_check.isChecked(),
            conflict=self.conflict_combo.currentData(),
            with_labels=self.labels_check.isChecked(),
            labels_dir=self.labels_edit.text().strip(),
            move=self.move_check.isChecked(),
            rename_seq=self.conflict_combo.currentData() == "rename_seq",
            prefix=self.seq_prefix_edit.text().strip(),
            width=self.seq_width_spin.value(),
            start=self.seq_start_spin.value(),
            sort_by=self.seq_sort_combo.currentData(),
        )
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.previews.connect(self._on_previews)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _append_log(self, text):
        self.log_view.appendPlainText(text)
        write_log(self.MODULE_TITLE, text)

    def _on_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def _on_previews(self, items, labels):
        self.browser.set_data(items, labels)

    def _on_finished(self, ok, skip, fail):
        self.start_btn.setEnabled(True)
        error = getattr(self._worker, "error_message", "")
        if error:
            QtWidgets.QMessageBox.warning(
                self, "异常终止",
                f"提取过程异常终止：{error}\n"
                f"已处理：成功 {ok} 张，跳过 {skip} 张，失败 {fail} 张。"
            )
            return
        QtWidgets.QMessageBox.information(
            self, "完成",
            f"提取完成：成功 {ok} 张，跳过 {skip} 张，失败 {fail} 张。"
        )
