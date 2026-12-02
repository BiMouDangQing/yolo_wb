"""标注合并模块：把多个标注目录（ISAT / labelImg，文件名相同、内容不同）合并成一个。

复用 tools/merge_labels.py 的 merge() 核心，后台 QThread 执行。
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


class MergeLabelsWorker(QtCore.QThread):
    """后台执行标注合并。"""

    log = Signal(str)
    progress = Signal(int, int)
    previews = Signal(object, object)
    finished = Signal(int, int)  # (合并图片数, 失败数)

    def __init__(self, inputs, out_path, out_fmt, images_dir, classes, parent=None):
        super().__init__(parent)
        self.inputs = inputs
        self.out_path = out_path
        self.out_fmt = out_fmt
        self.images_dir = images_dir
        self.classes = classes

    def run(self):
        mod = _load_tools_module("merge_labels")
        try:
            images = mod.merge(
                self.inputs, self.out_path, out_fmt=self.out_fmt,
                images_dir=self.images_dir or None, classes=self.classes,
                log=self.log.emit, progress=self.progress.emit,
            )
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"合并异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 1)
            return

        self._build_previews(images)
        self.finished.emit(len(images), 0)

    def _build_previews(self, images):
        if not images or not self.images_dir:
            return
        lc = _load_tools_module("label_convert")
        img_index = lc.find_images(self.images_dir)
        thumbs = []
        labels = []
        import cv2
        for im in images[:200]:
            img_path = img_index.get(Path(im["file_name"]).stem)
            if img_path is None:
                continue
            img = self._imread(str(img_path))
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

    @staticmethod
    def _imread(path):
        import cv2
        import numpy as np
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)


class MergeLabelsModule(QtWidgets.QWidget):
    MODULE_TITLE = "标注合并"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._input_rows = []
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "把多个标注目录（ISAT / labelImg）合并成一个：文件名相同、但标注的类别/目标/范围\n"
            "不一致时，将同名图的标注全部叠加，类别取并集。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 输入目录列表
        layout.addWidget(QtWidgets.QLabel("输入标注目录（可多个）:"))
        self.inputs_container = QtWidgets.QVBoxLayout()
        layout.addLayout(self.inputs_container)
        self._add_input_row()  # 默认两个空行
        self._add_input_row()

        add_btn = QtWidgets.QPushButton("＋ 添加目录")
        add_btn.clicked.connect(lambda: self._add_input_row())
        layout.addWidget(add_btn)

        # 输出
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("合并结果输出目录")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 输出格式
        fmt_row = QtWidgets.QHBoxLayout()
        fmt_row.addWidget(QtWidgets.QLabel("输出格式:"))
        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItem("ISAT (JSON)", "isat")
        self.fmt_combo.addItem("labelImg (JSON)", "labelimg")
        self.fmt_combo.addItem("YOLO (txt)", "yolo")
        self.fmt_combo.addItem("Pascal VOC (XML)", "voc")
        self.fmt_combo.addItem("COCO (JSON)", "coco")
        fmt_row.addWidget(self.fmt_combo)
        fmt_row.addSpacing(16)
        fmt_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("可选（YOLO 输出时必填）")
        fmt_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        fmt_row.addWidget(img_btn)
        layout.addLayout(fmt_row)

        # 类别
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("类别 classes:"))
        self.classes_edit = QtWidgets.QLineEdit()
        self.classes_edit.setPlaceholderText("留空自动收集（合并后类别并集）")
        cls_row.addWidget(self.classes_edit, 1)
        layout.addLayout(cls_row)

        # 预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置
        self.history_bar = HistoryBar("merge_labels", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始合并")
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

    def _add_input_row(self):
        row = QtWidgets.QHBoxLayout()
        edit = QtWidgets.QLineEdit()
        edit.setPlaceholderText(f"标注目录 {len(self._input_rows) + 1}")
        row.addWidget(edit, 1)
        btn = QtWidgets.QPushButton("浏览")
        btn.clicked.connect(lambda _=False, e=edit: self._pick_input(e))
        row.addWidget(btn)
        self.inputs_container.addLayout(row)
        self._input_rows.append(edit)

    def _pick_input(self, edit):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标注目录")
        if path:
            edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("merge_labels"))

    def _apply_config(self, cfg):
        inputs = cfg.get("inputs", [])
        if isinstance(inputs, list):
            for i, edit in enumerate(self._input_rows):
                edit.setText(inputs[i] if i < len(inputs) else "")
            # 若历史有更多目录，补齐行
            while len(self._input_rows) < len(inputs):
                self._add_input_row()
                self._input_rows[-1].setText(inputs[len(self._input_rows) - 1])
        self.out_edit.setText(cfg.get("out_dir", ""))
        fmt = cfg.get("format", "isat")
        idx = self.fmt_combo.findData(fmt)
        if idx >= 0:
            self.fmt_combo.setCurrentIndex(idx)
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.classes_edit.setText(cfg.get("classes", ""))

    def _persist_config(self):
        inputs = [e.text().strip() for e in self._input_rows if e.text().strip()]
        save_config("merge_labels", {
            "inputs": inputs,
            "out_dir": self.out_edit.text().strip(),
            "format": self.fmt_combo.currentData(),
            "images_dir": self.images_edit.text().strip(),
            "classes": self.classes_edit.text().strip(),
        })

    def _start(self):
        inputs = [e.text().strip() for e in self._input_rows if e.text().strip()]
        out_dir = self.out_edit.text().strip()
        if len(inputs) < 2:
            QtWidgets.QMessageBox.warning(self, "提示", "请至少填写两个输入标注目录。")
            return
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择输出目录。")
            return

        self._persist_config()
        self.log_view.clear()
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = MergeLabelsWorker(
            inputs=inputs,
            out_path=out_dir,
            out_fmt=self.fmt_combo.currentData(),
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

    def _on_finished(self, count, failed):
        self.start_btn.setEnabled(True)
        if failed:
            QtWidgets.QMessageBox.warning(
                self, "完成（含失败）",
                f"合并完成：共 {count} 张图，失败 {failed}。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成", f"合并完成：共 {count} 张图。"
            )
