"""图片重命名模块：把图片按序号从指定起点开始连续命名。

命名格式：
    {前缀}{序号:0{位数}d}{原扩展名}
    例如前缀 img_、起始 1、位数 4 → img_0001.jpg、img_0002.jpg…

支持两种输出方式：
- 复制到新文件夹：原图不动，新命名文件写入输出目录（默认，更安全）；
- 原地重命名：直接改原图文件名（可同步重命名对应 YOLO 标签）。

同步标签：可选，自动检测 images 同级 labels 目录，把同名 .txt 同步重命名 / 复制。
"""

import os
import re
import shutil
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

# 可同步重命名的标签文件格式（与图片同名、扩展名不同）
LABEL_EXTS = {
    ".TXT", ".JSON", ".XML", ".YAML", ".YML", ".CSV",
}


def _natural_key(name):
    """自然排序键：把数字段转成整数，避免 2 > 10 这种字典序问题。"""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def _find_labels_dir(images_dir):
    """自动检测与 images 对应的 labels 目录，找不到返回 None。"""
    p = Path(images_dir).expanduser()
    # 情况 1：images/train -> labels/train
    if p.name != "images":
        candidate = p.parent.parent / "labels" / p.name
        if candidate.is_dir():
            return candidate
    # 情况 2：images -> labels
    candidate = p.parent / "labels"
    if candidate.is_dir():
        return candidate
    return None


class RenameWorker(QtCore.QThread):
    """后台执行图片重命名，避免阻塞界面。"""

    log = Signal(str)
    progress = Signal(int, int)      # (当前进度, 总数)
    finished = Signal(int, int)      # (成功数, 失败数)

    def __init__(self, images_dir, labels_dir, output_dir, inplace,
                 start_seq, width, prefix, sort_by, sync_labels, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir          # 为空时自动检测
        self.output_dir = output_dir
        self.inplace = inplace                # True=原地重命名，False=复制到新文件夹
        self.start_seq = start_seq            # 起始序号（不叫 start，避免覆盖 QThread.start 方法）
        self.width = width
        self.prefix = prefix
        self.sort_by = sort_by                # name / mtime
        self.sync_labels = sync_labels

    def _new_name(self, seq):
        return f"{self.prefix}{seq:0{self.width}d}"

    def _sorted_files(self, images):
        files = [p for p in images.rglob("*")
                 if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS]
        if self.sort_by == "mtime":
            files.sort(key=lambda p: p.stat().st_mtime)
        else:
            files.sort(key=lambda p: _natural_key(p.name))
        return files

    def _sorted_label_files(self, labels):
        """收集标签目录下的标签文件（支持多种扩展名），按自然排序。"""
        files = [p for p in labels.rglob("*")
                 if p.is_file() and p.suffix.upper() in LABEL_EXTS]
        if self.sort_by == "mtime":
            files.sort(key=lambda p: p.stat().st_mtime)
        else:
            files.sort(key=lambda p: _natural_key(p.name))
        return files

    def run(self):
        images = Path(self.images_dir).expanduser()
        has_images = images.is_dir()
        files = self._sorted_files(images) if has_images else []

        # 标签目录（无图片时也可用标签目录作为驱动）
        labels = None
        if self.sync_labels or not files:
            if str(self.labels_dir).strip():
                labels = Path(self.labels_dir).expanduser()
            elif has_images:
                labels = _find_labels_dir(images)
            if labels is not None and not labels.is_dir():
                self.log.emit(f"标签目录不存在：{labels}")
                labels = None

        # 无图片时：以标签文件为驱动，仅重命名标签
        label_only = not files
        if label_only:
            if labels is None:
                self.log.emit("图片文件夹中没有找到图片，且未提供有效的标签目录。")
                self.finished.emit(0, 0)
                return
            label_files = self._sorted_label_files(labels)
            if not label_files:
                self.log.emit("标签目录中没有找到标签文件。")
                self.finished.emit(0, 0)
                return
            self.log.emit(f"未找到图片，改为「仅重命名标签」模式，"
                          f"共 {len(label_files)} 个标签文件。")
            self._run_label_only(label_files, labels)
            return

        if not self.inplace:
            out = Path(self.output_dir).expanduser()
            if not str(self.output_dir).strip():
                self.log.emit("复制模式下必须指定输出目录。")
                self.finished.emit(0, 0)
                return
            out.mkdir(parents=True, exist_ok=True)

        if labels is not None and not labels.is_dir():
            labels = None
        if labels is not None:
            self.log.emit(f"同步标签目录：{labels}")

        self.log.emit(f"共 {len(files)} 张图片，起始数字 {self.start_seq}，"
                      f"补零 {self.width} 位，前缀 {self.prefix or '（无）'}，"
                      f"方式：{'原地重命名' if self.inplace else '复制到新文件夹'}。")

        # 复制模式下：目标目录与图片目录相同时，等同于原地重命名会互相覆盖，直接拒绝
        if not self.inplace and out.resolve() == images.resolve():
            self.log.emit("输出目录不能与图片文件夹相同（请换一个目录，或改用「原地重命名」）。")
            self.finished.emit(0, 0)
            return

        ok = 0
        fail = 0
        total = len(files)
        for i, src in enumerate(files):
            self.progress.emit(i + 1, total)
            seq = self.start_seq + i
            new_stem = self._new_name(seq)
            ext = src.suffix.lower() or ".jpg"

            if self.inplace:
                dst_img = src.with_name(new_stem + ext)
            else:
                dst_img = out / (new_stem + ext)

            # 目标已存在且不是源文件本身 → 跳过，避免覆盖
            if dst_img.exists() and dst_img.resolve() != src.resolve():
                fail += 1
                self.log.emit(f"[跳过] 目标已存在：{dst_img.name}（来自 {src.name}）")
                continue

            try:
                if self.inplace:
                    shutil.move(str(src), str(dst_img))
                else:
                    shutil.copy2(src, dst_img)
                # 同步标签（支持 .txt / .json / .xml 等多种格式）
                if labels is not None:
                    for ext_lbl in LABEL_EXTS:
                        src_lbl = labels / (src.stem + ext_lbl.lower())
                        if not src_lbl.is_file():
                            src_lbl = labels / (src.stem + ext_lbl)
                        if not src_lbl.is_file():
                            continue
                        if self.inplace:
                            dst_lbl = labels / (new_stem + src_lbl.suffix)
                            shutil.move(str(src_lbl), str(dst_lbl))
                        else:
                            out_labels = out.parent / "labels" \
                                if out.name == "images" else out / "labels"
                            out_labels.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src_lbl, out_labels / (new_stem + src_lbl.suffix))
                self.log.emit(f"[{i + 1}/{total}] {src.name} -> {dst_img.name}")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                fail += 1
                self.log.emit(f"[失败] {src.name}：{exc}")

        self.log.emit(f"\n完成：成功重命名 {ok} 张，失败/跳过 {fail} 张。")
        self.finished.emit(ok, fail)

    def _run_label_only(self, label_files, labels):
        """仅重命名标签（无图片时）：原地重命名标签文件。"""
        self.log.emit(f"起始数字 {self.start_seq}，补零 {self.width} 位，"
                      f"前缀 {self.prefix or '（无）'}，原地重命名标签。")
        ok = 0
        fail = 0
        total = len(label_files)
        for i, src in enumerate(label_files):
            self.progress.emit(i + 1, total)
            seq = self.start_seq + i
            new_stem = self._new_name(seq)
            dst = src.with_name(new_stem + src.suffix)

            if dst.resolve() == src.resolve():
                ok += 1
                continue
            if dst.exists():
                fail += 1
                self.log.emit(f"[跳过] 目标已存在：{dst.name}（来自 {src.name}）")
                continue
            try:
                shutil.move(str(src), str(dst))
                self.log.emit(f"[{i + 1}/{total}] {src.name} -> {dst.name}")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                fail += 1
                self.log.emit(f"[失败] {src.name}：{exc}")

        self.log.emit(f"\n完成：成功重命名 {ok} 个标签，失败/跳过 {fail} 个。")
        self.finished.emit(ok, fail)


class RenameModule(QtWidgets.QWidget):
    MODULE_TITLE = "图片重命名"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "把图片按序号从指定起点开始连续命名，例如前缀 img_、起始 1、位数 4 → img_0001.jpg。\n"
            "可同步重命名同名标签（.txt / .json / .xml / .yaml / .csv），保证图片与标签配对不丢失。\n"
            "若图片目录为空/不存在，会自动切换为「仅重命名标签」模式（原地重命名标签目录下的文件）。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 图片文件夹
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("图片文件夹:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 输出方式
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("输出方式:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["复制到新文件夹", "原地重命名"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # 输出目录（仅复制模式）
        self.out_row = QtWidgets.QHBoxLayout()
        self.out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("新命名图片的输出目录（复制模式必填）")
        self.out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        self.out_row.addWidget(out_btn)
        layout.addLayout(self.out_row)

        # 标签目录（可选）
        lab_row = QtWidgets.QHBoxLayout()
        lab_row.addWidget(QtWidgets.QLabel("标签目录:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("留空则自动检测 images 同级 labels 目录")
        lab_row.addWidget(self.labels_edit, 1)
        lab_btn = QtWidgets.QPushButton("浏览")
        lab_btn.clicked.connect(self._pick_labels)
        lab_row.addWidget(lab_btn)
        layout.addLayout(lab_row)

        # 参数
        param_row = QtWidgets.QHBoxLayout()
        param_row.addWidget(QtWidgets.QLabel("起始序号:"))
        self.start_spin = QtWidgets.QSpinBox()
        self.start_spin.setRange(0, 1000000)
        self.start_spin.setValue(1)
        param_row.addWidget(self.start_spin)
        param_row.addSpacing(12)
        param_row.addWidget(QtWidgets.QLabel("补零位数:"))
        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(0, 8)
        self.width_spin.setValue(4)
        self.width_spin.setToolTip("0 = 纯数字（如 801）；4 = 补零（如 0801）")
        param_row.addWidget(self.width_spin)
        param_row.addSpacing(12)
        param_row.addWidget(QtWidgets.QLabel("前缀:"))
        self.prefix_edit = QtWidgets.QLineEdit()
        self.prefix_edit.setPlaceholderText("可选，如 img_")
        self.prefix_edit.setMaximumWidth(120)
        param_row.addWidget(self.prefix_edit)
        param_row.addStretch()
        layout.addLayout(param_row)

        # 排序 + 同步标签
        opt_row = QtWidgets.QHBoxLayout()
        opt_row.addWidget(QtWidgets.QLabel("排序方式:"))
        self.sort_combo = QtWidgets.QComboBox()
        self.sort_combo.addItem("修改时间", "mtime")
        self.sort_combo.addItem("文件名（自然排序）", "name")
        opt_row.addWidget(self.sort_combo)
        opt_row.addSpacing(16)
        self.sync_check = QtWidgets.QCheckBox("同步重命名同名标签（.txt/.json/.xml 等）")
        self.sync_check.setChecked(True)
        opt_row.addWidget(self.sync_check)
        opt_row.addStretch()
        layout.addLayout(opt_row)

        # 历史配置恢复
        self.history_bar = HistoryBar("rename", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始重命名")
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

        self._on_mode_changed()

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if path:
            self.images_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标签目录")
        if path:
            self.labels_edit.setText(path)

    def _on_mode_changed(self):
        inplace = self.mode_combo.currentIndex() == 1
        self.out_row.itemAt(0).widget().setEnabled(not inplace)
        self.out_edit.setEnabled(not inplace)
        for i in range(1, self.out_row.count()):
            w = self.out_row.itemAt(i).widget()
            if w is not None:
                w.setEnabled(not inplace)

    def _restore_config(self):
        self._apply_config(load_config("rename"))

    def _apply_config(self, cfg):
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.out_edit.setText(cfg.get("output_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.mode_combo.setCurrentIndex(1 if cfg.get("inplace") else 0)
        self.start_spin.setValue(int(cfg.get("start", 1)))
        self.width_spin.setValue(int(cfg.get("width", 4)))
        self.prefix_edit.setText(cfg.get("prefix", ""))
        idx = self.sort_combo.findData(cfg.get("sort_by", "mtime"))
        self.sort_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.sync_check.setChecked(bool(cfg.get("sync_labels", True)))

    def _persist_config(self):
        save_config("rename", {
            "images_dir": self.images_edit.text().strip(),
            "output_dir": self.out_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "inplace": self.mode_combo.currentIndex() == 1,
            "start": self.start_spin.value(),
            "width": self.width_spin.value(),
            "prefix": self.prefix_edit.text().strip(),
            "sort_by": self.sort_combo.currentData(),
            "sync_labels": self.sync_check.isChecked(),
        })

    def _start(self):
        images_dir = self.images_edit.text().strip()
        labels_dir = self.labels_edit.text().strip()

        inplace = self.mode_combo.currentIndex() == 1
        output_dir = self.out_edit.text().strip()

        # 图片目录与标签目录至少要有一个
        if not images_dir and not labels_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择图片文件夹或标签目录。")
            return
        # 图片目录存在才要求复制模式下的输出目录
        has_images = bool(images_dir) and os.path.isdir(images_dir)
        if has_images and not inplace and not output_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "复制模式下请选择输出目录。")
            return

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = RenameWorker(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=output_dir,
            inplace=inplace,
            start_seq=self.start_spin.value(),
            width=self.width_spin.value(),
            prefix=self.prefix_edit.text().strip(),
            sort_by=self.sort_combo.currentData(),
            sync_labels=self.sync_check.isChecked(),
        )
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _append_log(self, text):
        self.log_view.appendPlainText(text)
        write_log(self.MODULE_TITLE, text)

    def _on_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def _on_finished(self, ok, fail):
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(100)
        self.start_btn.setEnabled(True)
