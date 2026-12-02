"""标注格式统一转换模块：VOC / ISAT / YOLO / COCO / labelImg 任意互转。

复用 tools/label_convert.py 的统一转换核心（IR），后台 QThread 执行。

两个下拉框：源格式 → 目标格式，五个格式任意互转，彻底替代旧的多套
「XX → YOLO」重复实现。
"""

import importlib.util
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules._preview import PreviewBrowser, make_thumb_bgr
from qt_binding import QtCore, QtGui, QtWidgets, Signal

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def imread_unicode(path):
    import cv2
    import numpy as np
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class LabelConvertWorker(QtCore.QThread):
    """后台执行统一标注转换。"""

    log = Signal(str)
    progress = Signal(int, int)
    previews = Signal(object, object)
    finished = Signal(int, int)  # (成功数, 失败数)

    def __init__(self, src_fmt, dst_fmt, src_path, dst_path, images_dir,
                 classes, parent=None):
        super().__init__(parent)
        self.src_fmt = src_fmt
        self.dst_fmt = dst_fmt
        self.src_path = src_path
        self.dst_path = dst_path
        self.images_dir = images_dir
        self.classes = classes

    def run(self):
        mod = _load_tools_module("label_convert")
        try:
            images = mod.convert(
                src_fmt=self.src_fmt,
                dst_fmt=self.dst_fmt,
                src_path=self.src_path,
                dst_path=self.dst_path,
                images_dir=self.images_dir or None,
                classes=self.classes,
                log=self.log.emit,
                progress=self.progress.emit,
            )
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"转换异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 0)
            return

        # 预览（抽样，绘制标注到图）
        self._build_previews(images)
        self.finished.emit(len(images), 0)

    def _build_previews(self, images):
        if not images or not self.images_dir:
            return
        mod = _load_tools_module("label_convert")
        img_index = mod.find_images(self.images_dir)
        thumbs = []
        labels = []
        import cv2
        for im in images[:200]:
            img_path = img_index.get(Path(im["file_name"]).stem)
            if img_path is None:
                continue
            img = imread_unicode(img_path)
            if img is None:
                continue
            for sh in im["shapes"]:
                color = (0, 200, 90)
                if sh["kind"] == "seg" and sh["points"]:
                    pts = []
                    for i in range(0, len(sh["points"]), 2):
                        pts.append((int(sh["points"][i]), int(sh["points"][i + 1])))
                    if len(pts) >= 3:
                        import numpy as np
                        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(img, [arr], True, color, 2)
                else:
                    x1, y1, x2, y2 = (int(v) for v in sh["bbox"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            thumbs.append(make_thumb_bgr(img))
            labels.append(f"{im['file_name']}（{len(im['shapes'])} 个标注）")
        if thumbs:
            self.previews.emit(thumbs, labels)


class LabelConvertModule(QtWidgets.QWidget):
    MODULE_TITLE = "标注转换"

    # 源/目标格式：显示名 -> 标识
    FORMAT_ITEMS = [
        ("Pascal VOC (XML)", "voc"),
        ("ISAT (JSON)", "isat"),
        ("YOLO (txt)", "yolo"),
        ("COCO (JSON)", "coco"),
        ("labelImg (JSON)", "labelimg"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "在 VOC / ISAT / YOLO / COCO / labelImg 五种标注格式之间任意互转。\n"
            "选择源格式与目标格式即可；检测框与分割多边形会自动识别并尽力保留，\n"
            "目标格式不支持多边形时自动降级为外接矩形。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 源 -> 目标
        fmt_row = QtWidgets.QHBoxLayout()
        fmt_row.addWidget(QtWidgets.QLabel("源格式:"))
        self.src_combo = QtWidgets.QComboBox()
        for name, key in self.FORMAT_ITEMS:
            self.src_combo.addItem(name, key)
        fmt_row.addWidget(self.src_combo)
        fmt_row.addSpacing(16)
        fmt_row.addWidget(QtWidgets.QLabel("目标格式:"))
        self.dst_combo = QtWidgets.QComboBox()
        for name, key in self.FORMAT_ITEMS:
            self.dst_combo.addItem(name, key)
        fmt_row.addWidget(self.dst_combo)
        fmt_row.addStretch()
        layout.addLayout(fmt_row)

        # 源路径
        src_row = QtWidgets.QHBoxLayout()
        src_row.addWidget(QtWidgets.QLabel("源路径:"))
        self.src_edit = QtWidgets.QLineEdit()
        self.src_edit.setPlaceholderText("源标注目录（COCO 为单个 JSON 文件）")
        src_row.addWidget(self.src_edit, 1)
        src_dir_btn = QtWidgets.QPushButton("文件夹")
        src_dir_btn.clicked.connect(self._pick_src_dir)
        src_row.addWidget(src_dir_btn)
        src_file_btn = QtWidgets.QPushButton("文件")
        src_file_btn.clicked.connect(self._pick_src_file)
        src_row.addWidget(src_file_btn)
        layout.addLayout(src_row)

        # 目标路径
        dst_row = QtWidgets.QHBoxLayout()
        dst_row.addWidget(QtWidgets.QLabel("目标路径:"))
        self.dst_edit = QtWidgets.QLineEdit()
        self.dst_edit.setPlaceholderText("目标标注目录（COCO 为单个 JSON 文件）")
        dst_row.addWidget(self.dst_edit, 1)
        dst_dir_btn = QtWidgets.QPushButton("文件夹")
        dst_dir_btn.clicked.connect(self._pick_dst_dir)
        dst_row.addWidget(dst_dir_btn)
        dst_file_btn = QtWidgets.QPushButton("文件")
        dst_file_btn.clicked.connect(self._pick_dst_file)
        dst_row.addWidget(dst_file_btn)
        layout.addLayout(dst_row)

        # images 目录（可选）
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("可选；YOLO 作为源时必填（用于确定尺寸）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 类别
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("类别 classes:"))
        self.classes_edit = QtWidgets.QLineEdit()
        self.classes_edit.setPlaceholderText("留空自动收集；或填 \"durian,background\"，或 classes.txt 路径")
        cls_row.addWidget(self.classes_edit, 1)
        layout.addLayout(cls_row)

        # 预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置
        self.history_bar = HistoryBar("label_convert", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始转换")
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

    def _pick_src_dir(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择源标注目录")
        if path:
            self.src_edit.setText(path)

    def _pick_src_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择源标注文件", "", "标注文件 (*.json *.xml *.txt);;所有文件 (*)"
        )
        if path:
            self.src_edit.setText(path)

    def _pick_dst_dir(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择目标标注目录")
        if path:
            self.dst_edit.setText(path)

    def _pick_dst_file(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "选择目标文件", "", "JSON 文件 (*.json);;所有文件 (*)"
        )
        if path:
            self.dst_edit.setText(path)

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("label_convert"))

    def _apply_config(self, cfg):
        s = cfg.get("src_fmt", "isat")
        si = self.src_combo.findData(s)
        if si >= 0:
            self.src_combo.setCurrentIndex(si)
        d = cfg.get("dst_fmt", "yolo")
        di = self.dst_combo.findData(d)
        if di >= 0:
            self.dst_combo.setCurrentIndex(di)
        self.src_edit.setText(cfg.get("src_path", ""))
        self.dst_edit.setText(cfg.get("dst_path", ""))
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.classes_edit.setText(cfg.get("classes", ""))

    def _persist_config(self):
        save_config("label_convert", {
            "src_fmt": self.src_combo.currentData(),
            "dst_fmt": self.dst_combo.currentData(),
            "src_path": self.src_edit.text().strip(),
            "dst_path": self.dst_edit.text().strip(),
            "images_dir": self.images_edit.text().strip(),
            "classes": self.classes_edit.text().strip(),
        })

    def _start(self):
        src_fmt = self.src_combo.currentData()
        dst_fmt = self.dst_combo.currentData()
        src_path = self.src_edit.text().strip()
        dst_path = self.dst_edit.text().strip()

        if not src_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择源标注路径。")
            return
        if not dst_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择目标标注路径。")
            return
        if src_fmt == dst_fmt:
            QtWidgets.QMessageBox.warning(self, "提示", "源格式与目标格式相同，无需转换。")
            return
        if src_fmt == "yolo" and not self.images_edit.text().strip():
            QtWidgets.QMessageBox.warning(
                self, "提示", "YOLO 作为源格式时，必须提供 images 目录（YOLO txt 不含尺寸信息）。"
            )
            return

        self._persist_config()
        self.log_view.clear()
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = LabelConvertWorker(
            src_fmt=src_fmt,
            dst_fmt=dst_fmt,
            src_path=src_path,
            dst_path=dst_path,
            images_dir=self.images_edit.text().strip(),
            classes=self.classes_edit.text().strip(),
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

    def _on_finished(self, ok, fail):
        self.start_btn.setEnabled(True)
        if fail:
            QtWidgets.QMessageBox.warning(
                self, "完成（含失败）",
                f"转换完成：成功 {ok} 张，失败 {fail} 张。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(self, "完成", f"转换完成：成功 {ok} 张。")
