"""YOLO ↔ COCO 标签格式互转模块。

复用 tools/yolo_coco.py 的 convert() 核心，后台 QThread 执行。

方向：
    - YOLO → COCO：扫描 images + labels，合并成一个 COCO JSON
    - COCO → YOLO：读取 COCO JSON，逐图写出 YOLO txt
"""

import importlib.util
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

# 项目根/tools：QT/modules/yolo_coco.py -> parents[2] 即项目根目录
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    """按文件名加载 tools 目录下的模块。"""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class YoloCocoWorker(QtCore.QThread):
    """后台执行 YOLO ↔ COCO 转换。"""

    log = Signal(str)
    progress = Signal(int, int)   # (当前进度, 总数)
    finished = Signal(int, int)   # (成功数, 失败数)

    def __init__(self, mode, images_dir, labels_dir, coco_path, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.coco_path = coco_path

    def run(self):
        mod = _load_tools_module("yolo_coco")
        try:
            stats = mod.convert(
                mode=self.mode,
                images_dir=self.images_dir,
                labels_dir=self.labels_dir,
                coco_path=self.coco_path,
                log=self.log.emit,
                progress=self.progress.emit,
            )
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"转换异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 0)
            return
        self.finished.emit(stats["ok"], stats["fail"])


class YoloCocoModule(QtWidgets.QWidget):
    MODULE_TITLE = "YOLO↔COCO"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "在 YOLO 标签（.txt，检测框 / 分割多边形）与 COCO JSON 之间双向转换。\n"
            "YOLO → COCO 会把图片目录下的所有标签合并成一个 COCO JSON；\n"
            "COCO → YOLO 会把 COCO JSON 逐图展开为 .txt，并生成 classes.txt。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 方向
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("转换方向:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("YOLO → COCO", "yolo2coco")
        self.mode_combo.addItem("COCO → YOLO", "coco2yolo")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # images 目录（仅 yolo2coco）
        self.img_row = QtWidgets.QHBoxLayout()
        self.img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("图片文件夹（YOLO→COCO 必填）")
        self.img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        self.img_row.addWidget(img_btn)
        layout.addLayout(self.img_row)

        # labels 目录
        self.lbl_row = QtWidgets.QHBoxLayout()
        self.lbl_label = QtWidgets.QLabel("labels 目录:")
        self.lbl_row.addWidget(self.lbl_label)
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("YOLO→COCO：标签目录；COCO→YOLO：输出目录")
        self.lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        self.lbl_row.addWidget(lbl_btn)
        layout.addLayout(self.lbl_row)

        # COCO 路径
        self.coco_row = QtWidgets.QHBoxLayout()
        self.coco_label = QtWidgets.QLabel("COCO 文件:")
        self.coco_row.addWidget(self.coco_label)
        self.coco_edit = QtWidgets.QLineEdit()
        self.coco_edit.setPlaceholderText("YOLO→COCO：输出 JSON 路径；COCO→YOLO：输入 JSON 路径")
        self.coco_row.addWidget(self.coco_edit, 1)
        coco_btn = QtWidgets.QPushButton("浏览")
        coco_btn.clicked.connect(self._pick_coco)
        self.coco_row.addWidget(coco_btn)
        layout.addLayout(self.coco_row)

        # 历史配置恢复
        self.history_bar = HistoryBar("yolo_coco", self._apply_config)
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

        self._on_mode_changed()

    def _on_mode_changed(self):
        """按方向切换 images 目录的启用状态与标签文案。"""
        is_coco2yolo = self.mode_combo.currentData() == "coco2yolo"
        self.images_edit.setEnabled(not is_coco2yolo)
        for i in range(self.img_row.count()):
            w = self.img_row.itemAt(i).widget()
            if w is not None:
                w.setEnabled(not is_coco2yolo)
        if is_coco2yolo:
            self.lbl_label.setText("输出目录:")
            self.coco_label.setText("COCO 输入文件:")
            self.labels_edit.setPlaceholderText("YOLO 标签输出目录")
            self.coco_edit.setPlaceholderText("选择 COCO JSON 输入文件")
        else:
            self.lbl_label.setText("labels 目录:")
            self.coco_label.setText("COCO 输出文件:")
            self.labels_edit.setPlaceholderText("YOLO 标签目录（留空=与图片同目录）")
            self.coco_edit.setPlaceholderText("COCO JSON 输出路径")

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 labels 目录")
        if path:
            self.labels_edit.setText(path)

    def _pick_coco(self):
        if self.mode_combo.currentData() == "coco2yolo":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "选择 COCO JSON", "", "JSON 文件 (*.json);;所有文件 (*)"
            )
        else:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "选择 COCO 输出路径", "", "JSON 文件 (*.json)"
            )
        if path:
            self.coco_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("yolo_coco"))

    def _apply_config(self, cfg):
        mode = cfg.get("mode", "yolo2coco")
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.coco_edit.setText(cfg.get("coco_path", ""))
        self._on_mode_changed()

    def _persist_config(self):
        save_config("yolo_coco", {
            "mode": self.mode_combo.currentData(),
            "images_dir": self.images_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "coco_path": self.coco_edit.text().strip(),
        })

    def _start(self):
        mode = self.mode_combo.currentData()
        images_dir = self.images_edit.text().strip()
        labels_dir = self.labels_edit.text().strip()
        coco_path = self.coco_edit.text().strip()

        if mode == "yolo2coco":
            if not images_dir:
                QtWidgets.QMessageBox.warning(self, "提示", "请选择 images 目录。")
                return
            if not labels_dir:
                labels_dir = images_dir  # 默认与图片同目录
            if not coco_path:
                QtWidgets.QMessageBox.warning(self, "提示", "请指定 COCO 输出路径。")
                return
        else:
            if not coco_path:
                QtWidgets.QMessageBox.warning(self, "提示", "请选择 COCO 输入文件。")
                return
            if not labels_dir:
                QtWidgets.QMessageBox.warning(self, "提示", "请指定 YOLO 标签输出目录。")
                return

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = YoloCocoWorker(
            mode=mode,
            images_dir=images_dir,
            labels_dir=labels_dir,
            coco_path=coco_path,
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
        self.start_btn.setEnabled(True)
        if fail:
            QtWidgets.QMessageBox.warning(
                self, "完成（含失败）",
                f"转换完成：成功 {ok} 张，失败 {fail} 张。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成", f"转换完成：成功 {ok} 张。"
            )
