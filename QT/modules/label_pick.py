"""标签挑选预览模块：筛选含有指定类别的图片，批量预览带框标注。

复用 tools/label_pick.py 的筛选逻辑，后台 QThread 执行，前端翻页预览。
"""

from pathlib import Path

import cv2
import numpy as np

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules._preview import PreviewBrowser, make_thumb_bgr
from qt_binding import QtCore, QtGui, QtWidgets, Signal

SUPPORTED_EXTS = {
    ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP", ".TIF", ".TIFF",
}

PALETTE = [
    (255, 60, 60), (60, 200, 90), (60, 120, 255), (255, 180, 40),
    (180, 60, 255), (60, 220, 220), (255, 120, 200), (160, 200, 40),
    (240, 140, 60), (100, 160, 255), (200, 80, 80), (80, 200, 140),
]


def load_class_names(labels_dir):
    """读取 labels 目录（或上级）的 classes.txt，返回类别名列表。"""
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
    """把输入解析成 class_id：纯数字直接当 ID，否则查类别名列表。"""
    value = (value or "").strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    if value in class_names:
        return class_names.index(value)
    return None


def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def find_images(images_dir):
    images_dir = Path(images_dir).expanduser()
    if not images_dir.is_dir():
        return {}
    return {
        p.stem: p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.upper() in SUPPORTED_EXTS
    }


def parse_label_file(path):
    """解析 YOLO 标签，返回 [(cls, kind, values)]。"""
    items = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(parts[0])
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if len(vals) == 4:
                items.append((cls, "detect", vals))
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                items.append((cls, "seg", vals))
    except OSError:
        pass
    return items


def draw_labels(img_bgr, items, class_names):
    """把标签绘制到 BGR 图上，返回新 BGR 图。"""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    for cls, kind, vals in items:
        color = PALETTE[cls % len(PALETTE)]
        if kind == "detect":
            cx, cy, bw, bh = vals
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        else:
            pts = []
            for i in range(0, len(vals), 2):
                pts.append((int(vals[i] * w), int(vals[i + 1] * h)))
            if len(pts) >= 3:
                arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [arr], True, color, 2)
    return out


class LabelPickWorker(QtCore.QThread):
    """后台筛选含有指定类别的图片。"""

    log = Signal(str)
    progress = Signal(int, int)
    previews = Signal(object, object)
    finished = Signal(int, int)  # (命中数, 总标签文件数)

    def __init__(self, images_dir, labels_dir, cls, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.cls = cls

    def run(self):
        images_dir = Path(self.images_dir).expanduser()
        labels_dir = Path(self.labels_dir).expanduser() if self.labels_dir else None
        if labels_dir is None:
            candidate = images_dir.parent / "labels"
            labels_dir = candidate if candidate.is_dir() else images_dir

        images = find_images(images_dir)
        if not images:
            self.log.emit("images 目录中没有找到图片。")
            self.finished.emit(0, 0)
            return

        class_names = load_class_names(labels_dir)
        target_id = resolve_cls(self.cls, class_names)
        if target_id is None:
            self.log.emit(f"无法解析类别：{self.cls!r}（可填数字 ID 或 classes.txt 里的类别名）")
            self.finished.emit(0, 0)
            return

        target_name = class_names[target_id] if class_names and target_id < len(class_names) else str(target_id)
        self.log.emit(f"类别表：{class_names or '（无 classes.txt）'}")
        self.log.emit(f"筛选类别：{target_name}（id={target_id}）")

        txt_files = sorted(p for p in labels_dir.rglob("*.txt")
                           if p.is_file() and p.name != "classes.txt")
        total = len(txt_files)

        thumbs = []
        thumb_labels = []
        hit = 0
        for i, txt in enumerate(txt_files):
            self.progress.emit(i + 1, total)
            has = self._has_class(txt, target_id)
            if not has:
                continue
            img = images.get(txt.stem)
            if img is None:
                self.log.emit(f"[警告] 命中但找不到图片：{txt.name}")
                continue
            hit += 1
            bgr = imread_unicode(img)
            if bgr is None:
                continue
            items = parse_label_file(txt)
            annotated = draw_labels(bgr, items, class_names)
            # 预览缩略图最多保留 500 张，命中数照常统计
            if len(thumbs) < 500:
                thumbs.append(make_thumb_bgr(annotated))
                thumb_labels.append(f"{img.name}（含 {target_name}，共 {len(items)} 个标签）")

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)

        self.log.emit(f"\n完成：共 {total} 个标签文件，命中 {hit} 张含「{target_name}」的图片。")
        self.finished.emit(hit, total)

    @staticmethod
    def _has_class(label_path, target_id):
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


class LabelPickModule(QtWidgets.QWidget):
    MODULE_TITLE = "标签挑选"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "筛选出「含有指定类别」的图片，批量预览带框标注。\n"
            "可填「类别名称」或「数字 ID」，自动读 labels 目录下的 classes.txt 解析。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # images 目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # labels 目录
        lbl_row = QtWidgets.QHBoxLayout()
        lbl_row.addWidget(QtWidgets.QLabel("labels 目录:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("留空自动检测 images 同级 labels 目录")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 目标类别
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("目标类别:"))
        self.cls_combo = QtWidgets.QComboBox()
        self.cls_combo.setEditable(True)
        self.cls_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.cls_combo.setMinimumWidth(200)
        self.cls_combo.setToolTip("类别名称（如 2-Puncture）或数字 ID（如 2）")
        cls_row.addWidget(self.cls_combo)
        cls_row.addStretch()
        layout.addLayout(cls_row)

        # 预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置
        self.history_bar = HistoryBar("label_pick", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始筛选")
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
            if not self.labels_edit.text().strip():
                cand = Path(path).parent / "labels"
                if cand.is_dir():
                    self.labels_edit.setText(str(cand))

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 labels 目录")
        if path:
            self.labels_edit.setText(path)
            self._load_class_names(path)

    def _load_class_names(self, labels_dir):
        names = load_class_names(labels_dir)
        if not names:
            return
        current = self.cls_combo.currentText()
        self.cls_combo.blockSignals(True)
        self.cls_combo.clear()
        self.cls_combo.addItems(names)
        self.cls_combo.setEditText(current if current else "")
        self.cls_combo.blockSignals(False)

    def _restore_config(self):
        self._apply_config(load_config("label_pick"))

    def _apply_config(self, cfg):
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.cls_combo.setEditText(str(cfg.get("cls", "")))
        labels_dir = cfg.get("labels_dir", "")
        if labels_dir:
            self._load_class_names(labels_dir)

    def _persist_config(self):
        save_config("label_pick", {
            "images_dir": self.images_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "cls": self.cls_combo.currentText().strip(),
        })

    def _start(self):
        images_dir = self.images_edit.text().strip()
        if not images_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 images 目录。")
            return
        cls = self.cls_combo.currentText().strip()
        if not cls:
            QtWidgets.QMessageBox.warning(self, "提示", "请填写目标类别（名称或 ID）。")
            return

        self._persist_config()
        self.log_view.clear()
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = LabelPickWorker(
            images_dir=images_dir,
            labels_dir=self.labels_edit.text().strip(),
            cls=cls,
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

    def _on_finished(self, hit, total):
        self.start_btn.setEnabled(True)
        QtWidgets.QMessageBox.information(
            self, "完成", f"筛选完成：{total} 个标签文件，命中 {hit} 张图片。"
        )
