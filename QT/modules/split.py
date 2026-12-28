"""数据集切分模块：把图片（及对应 YOLO 标签）随机切分为 train / val / test。

输出结构（可选 labels，可选 data.yaml）：
    <输出目录>/
      images/train | val | test
      labels/train | val | test      （提供 labels 目录时）
      data.yaml                      （勾选生成时）
"""

import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

from modules._preview import PreviewBrowser, make_thumb_rgb

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}


def _transfer(src, dst, mode):
    """复制或移动文件到目标位置。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "move":
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)


def _find_classes_txt(labels_dir):
    """在 labels 目录本身、上一级、再上一级查找 classes.txt，返回路径；找不到返回 None。"""
    d = Path(labels_dir).expanduser()
    for _ in range(3):
        p = d / "classes.txt"
        if p.is_file():
            return p
        if d.parent == d:
            break
        d = d.parent
    return None


def _names_from_classes_txt(labels_dir):
    """返回 (类别名列表, classes.txt 路径)；找不到或读不到返回 ([], None)。"""
    p = _find_classes_txt(labels_dir)
    if p is None:
        return [], None
    try:
        # utf-8-sig：等价 utf-8，但会剔除 Windows 工具写出的 BOM，避免首个类名带 \ufeff
        lines = p.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    except OSError:
        return [], None
    return [ln.strip() for ln in lines if ln.strip()], p


def _placeholder_names(n):
    """占位类别名：class0, class1, ..."""
    return [f"class{i}" for i in range(n)]


def _is_default_names(names):
    """空列表，或恰好等于占位序列 class0/class1/... 时，视为「用户未指定类别名」。"""
    return not names or names == _placeholder_names(len(names))


def _save_classes_txt(src, out):
    """把 classes.txt 写到 out/labels/classes.txt；已存在则不覆盖。"""
    dst = Path(out) / "labels" / "classes.txt"
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


class SplitWorker(QtCore.QThread):
    """后台执行数据集切分，避免阻塞界面。"""

    log = Signal(str)
    progress = Signal(int, int)  # (当前进度, 总数)
    previews = Signal(object, object)  # (缩略图列表, 文件名列表)
    finished = Signal(int, int)  # (已切分图片数, 缺失标签数)

    def __init__(self, images_dir, labels_dir, output_dir, train_pct, val_pct,
                 mode, seed, gen_yaml, nc, names, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.output_dir = output_dir
        self.train_pct = train_pct
        self.val_pct = val_pct
        self.mode = mode  # copy / move
        self.seed = seed
        self.gen_yaml = gen_yaml
        self.nc = nc
        self.names = names

    def run(self):
        images = Path(self.images_dir).expanduser()
        if not images.is_dir():
            self.log.emit(f"images 目录不存在：{images}")
            self.finished.emit(0, 0)
            return

        files = sorted(
            p for p in images.rglob("*")
            if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
        )
        if not files:
            self.log.emit("images 目录中没有找到图片。")
            self.finished.emit(0, 0)
            return

        # 打乱顺序
        shuffled = files[:]
        if self.seed:
            random.Random(self.seed).shuffle(shuffled)
        else:
            random.shuffle(shuffled)

        # 预览示例图（前 200 张）
        thumbs = []
        thumb_labels = []
        for p in shuffled[:200]:
            try:
                with Image.open(p) as im:
                    thumbs.append(make_thumb_rgb(ImageOps.exif_transpose(im)))
                thumb_labels.append(p.name)
            except Exception as exc:  # noqa: BLE001
                self.log.emit(f"缩略图生成失败：{p}（{exc}）")

        n = len(shuffled)
        n_train = int(round(n * self.train_pct / 100))
        n_val = int(round(n * self.val_pct / 100))
        # 修正边界，保证 test 不为负
        n_train = max(0, min(n_train, n))
        n_val = max(0, min(n_val, n - n_train))
        n_test = n - n_train - n_val

        splits = [
            ("train", shuffled[:n_train]),
            ("val", shuffled[n_train:n_train + n_val]),
            ("test", shuffled[n_train + n_val:]),
        ]

        out = Path(self.output_dir).expanduser()
        labels_dir = Path(self.labels_dir).expanduser() if self.labels_dir else None

        self.log.emit(
            f"共 {n} 张图片：train {n_train} / val {n_val} / test {n_test}，"
            f"模式：{'移动' if self.mode == 'move' else '复制'}"
        )

        missing = 0
        done = 0
        for subset, flist in splits:
            img_dst_dir = out / "images" / subset
            lbl_dst_dir = out / "labels" / subset
            for src in flist:
                done += 1
                self.progress.emit(done, n)
                rel = src.relative_to(images)
                _transfer(src, img_dst_dir / rel, self.mode)

                if labels_dir is not None:
                    lbl_src = labels_dir / rel.with_suffix(".txt")
                    if lbl_src.is_file():
                        _transfer(lbl_src, lbl_dst_dir / rel.with_suffix(".txt"), self.mode)
                    else:
                        missing += 1
                        self.log.emit(f"[无标签] {rel}")

        if self.gen_yaml:
            self._write_yaml(out, labels_dir is not None)

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)

        self.log.emit(f"\n完成：已切分 {n} 张图片" +
                      (f"，缺失标签 {missing} 个。" if missing else "。"))
        self.finished.emit(n, missing)

    def _write_yaml(self, out, has_labels):
        user_names = [x.strip() for x in self.names.split(",") if x.strip()]
        classes_src = None
        if user_names and not _is_default_names(user_names):
            names = user_names  # 用户显式指定优先，不覆盖
        else:
            labels_dir = Path(self.labels_dir).expanduser() if self.labels_dir else None
            names, classes_src = _names_from_classes_txt(labels_dir) if labels_dir else ([], None)
            if names:
                self.log.emit(f"已从 classes.txt 读取类别（{len(names)} 类）：" + ", ".join(names))
            else:
                names = _placeholder_names(self.nc)
                self.log.emit("未找到 classes.txt，回退占位类别名：" + ", ".join(names))
        if classes_src is not None:
            _save_classes_txt(classes_src, out)
        nc = len(names) if names else self.nc

        lines = [
            f"path: {out.as_posix()}",
            "train: images/train",
            "val: images/val",
        ]
        if has_labels:
            lines.append("test: images/test")
        lines.append(f"nc: {nc}")
        lines.append(f"names: {json.dumps(names, ensure_ascii=False)}")

        yaml_path = out / "data.yaml"
        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.log.emit(f"已生成 {yaml_path}")


class SplitModule(QtWidgets.QWidget):
    MODULE_TITLE = "数据集切分"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "按比例把图片随机切分为 train / val / test。\n"
            "提供 labels 目录时，会同步切分同名 .txt 标签（YOLO 格式）。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # images 目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("选择图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # labels 目录
        lbl_row = QtWidgets.QHBoxLayout()
        lbl_row.addWidget(QtWidgets.QLabel("labels 目录:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("可选，YOLO 标签文件夹（.txt 与图片同名）")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 输出目录
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText("切分结果保存到该目录")
        out_row.addWidget(self.output_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_output)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 比例
        ratio_row = QtWidgets.QHBoxLayout()
        ratio_row.addWidget(QtWidgets.QLabel("train %:"))
        self.train_spin = QtWidgets.QSpinBox()
        self.train_spin.setRange(0, 100)
        self.train_spin.setValue(80)
        ratio_row.addWidget(self.train_spin)
        ratio_row.addSpacing(12)
        ratio_row.addWidget(QtWidgets.QLabel("val %:"))
        self.val_spin = QtWidgets.QSpinBox()
        self.val_spin.setRange(0, 100)
        self.val_spin.setValue(10)
        ratio_row.addWidget(self.val_spin)
        ratio_row.addWidget(QtWidgets.QLabel("  (test 自动 = 100 - train - val)"))
        ratio_row.addStretch()
        layout.addLayout(ratio_row)

        # 选项
        opt_row = QtWidgets.QHBoxLayout()
        opt_row.addWidget(QtWidgets.QLabel("模式:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("复制（保留原文件）", "copy")
        self.mode_combo.addItem("移动（原文件转移到输出目录）", "move")
        opt_row.addWidget(self.mode_combo)
        opt_row.addSpacing(12)
        opt_row.addWidget(QtWidgets.QLabel("随机种子:"))
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        self.seed_spin.setToolTip("0 表示每次随机，其余数值可复现切分结果")
        opt_row.addWidget(self.seed_spin)
        opt_row.addStretch()
        layout.addLayout(opt_row)

        # data.yaml
        yaml_row = QtWidgets.QHBoxLayout()
        self.yaml_check = QtWidgets.QCheckBox("生成 data.yaml")
        self.yaml_check.setChecked(True)
        yaml_row.addWidget(self.yaml_check)
        yaml_row.addWidget(QtWidgets.QLabel("类别数 nc:"))
        self.nc_spin = QtWidgets.QSpinBox()
        self.nc_spin.setRange(1, 1000)
        self.nc_spin.setValue(1)
        yaml_row.addWidget(self.nc_spin)
        yaml_row.addWidget(QtWidgets.QLabel("类别名(逗号分隔):"))
        self.names_edit = QtWidgets.QLineEdit("class0")
        yaml_row.addWidget(self.names_edit, 1)
        layout.addLayout(yaml_row)

        # 翻页预览（示例图片）
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置恢复
        self.history_bar = HistoryBar("split", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始切分")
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

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 labels 目录")
        if path:
            self.labels_edit.setText(path)

    def _pick_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.output_edit.setText(path)

    def _restore_config(self):
        """恢复上次保存的路径与参数。"""
        self._apply_config(load_config("split"))

    def _apply_config(self, cfg):
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.output_edit.setText(cfg.get("output_dir", ""))
        self.train_spin.setValue(int(cfg.get("train_pct", 80)))
        self.val_spin.setValue(int(cfg.get("val_pct", 10)))
        self.seed_spin.setValue(int(cfg.get("seed", 42)))
        self.nc_spin.setValue(int(cfg.get("nc", 1)))
        self.names_edit.setText(cfg.get("names", "class0"))
        self.yaml_check.setChecked(bool(cfg.get("gen_yaml", True)))
        mode = cfg.get("mode", "copy")
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)

    def _persist_config(self):
        """保存当前路径与参数。"""
        save_config("split", {
            "images_dir": self.images_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "output_dir": self.output_edit.text().strip(),
            "train_pct": self.train_spin.value(),
            "val_pct": self.val_spin.value(),
            "mode": self.mode_combo.currentData(),
            "seed": self.seed_spin.value(),
            "gen_yaml": self.yaml_check.isChecked(),
            "nc": self.nc_spin.value(),
            "names": self.names_edit.text(),
        })

    def _start(self):
        images_dir = self.images_edit.text().strip()
        output_dir = self.output_edit.text().strip()
        train_pct = self.train_spin.value()
        val_pct = self.val_spin.value()

        if not images_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 images 目录。")
            return
        if not output_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择输出目录。")
            return
        if train_pct + val_pct > 100:
            QtWidgets.QMessageBox.warning(self, "提示", "train + val 比例不能超过 100。")
            return

        self._persist_config()
        self.log_view.clear()
        self.log_view.appendPlainText("开始切分...")
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = SplitWorker(
            images_dir=images_dir,
            labels_dir=self.labels_edit.text().strip(),
            output_dir=output_dir,
            train_pct=train_pct,
            val_pct=val_pct,
            mode=self.mode_combo.currentData(),
            seed=self.seed_spin.value(),
            gen_yaml=self.yaml_check.isChecked(),
            nc=self.nc_spin.value(),
            names=self.names_edit.text(),
        )
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.previews.connect(self._on_previews)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def _append_log(self, text):
        self.log_view.appendPlainText(text)
        write_log(self.MODULE_TITLE, text)

    def _on_previews(self, items, labels):
        self.browser.set_data(items, labels)

    def _on_finished(self, count, missing):
        self.start_btn.setEnabled(True)
        QtWidgets.QMessageBox.information(
            self, "完成", f"切分完成：共 {count} 张图片" +
            (f"，{missing} 张缺失标签。" if missing else "。")
        )
