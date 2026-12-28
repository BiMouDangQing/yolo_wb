"""模型预测筛选模块：导入模型 → 对图片批量推理 → 按置信度筛选命中图片。

复用 tools/predict_filter.py 的 filter_images() 核心，后台 QThread 执行，避免阻塞界面。

功能：
    - 导入 YOLO 模型对图片批量推理
    - 取每张图所有框的最大置信度作为代表值，与阈值按「大于 / 小于 / 等于 / 区间内 / 区间外」比较
    - 区间比较使用第二个阈值（第二阈值），边界自动按 min/max 归一化：
      区间内（between）为 lo < value < hi，区间外（outside）为 value < lo 或 value > hi
    - 命中的图片按「复制」或「移动」输出到输出目录
"""

from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

import importlib.util

# 项目根/tools：QT/modules/predict_filter.py -> parents[2] 即项目根目录
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    """按文件名加载 tools 目录下的模块，避免与第三方同名模块冲突。"""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PredictFilterWorker(QtCore.QThread):
    """后台执行模型预测筛选。"""

    log = Signal(str)
    progress = Signal(int, int)   # (当前进度, 总数)
    finished = Signal(int, int)   # (命中数, 总数)

    def __init__(self, model_path, images_dir, out_dir, conf, conf2, compare, mode,
                 stretch=False, target_class="", parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.images_dir = images_dir
        self.out_dir = out_dir
        self.conf = conf
        self.conf2 = conf2
        self.compare = compare
        self.mode = mode
        self.stretch = stretch
        self.target_class = target_class

    def run(self):
        mod = _load_tools_module("predict_filter")
        try:
            stats = mod.filter_images(
                model_path=self.model_path,
                images_dir=self.images_dir,
                out_dir=self.out_dir,
                conf=self.conf,
                conf2=self.conf2,
                compare=self.compare,
                mode=self.mode,
                stretch=self.stretch,
                target_class=self.target_class,
                log=self.log.emit,
                progress=self.progress.emit,
            )
        except SystemExit as exc:
            self.log.emit(f"无法完成预测筛选：{exc}")
            self.finished.emit(0, 0)
            return
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"预测筛选异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 0)
            return

        self.finished.emit(stats["matched"], stats["total"])


class PredictFilterModule(QtWidgets.QWidget):
    MODULE_TITLE = "预测筛选"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "导入一个模型，对图片批量推理，按置信度筛选出命中的图片。\n"
            "可指定目标类别，只针对该类别筛选（留空则针对全部类别）；\n"
            "每张图取对应框的最大置信度作为代表值，与阈值比较（大于 / 小于 / 等于 / 区间内 / 区间外）；\n"
            "区间内（第二阈值与阈值之间）、区间外（低于较小阈值或高于较大阈值）；\n"
            "命中的图片可复制或移动到输出目录。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 模型文件
        model_row = QtWidgets.QHBoxLayout()
        model_row.addWidget(QtWidgets.QLabel("模型文件:"))
        self.model_edit = QtWidgets.QLineEdit()
        self.model_edit.setPlaceholderText("选择 .pt 模型（检测或分割）")
        model_row.addWidget(self.model_edit, 1)
        model_btn = QtWidgets.QPushButton("浏览")
        model_btn.clicked.connect(self._pick_model)
        model_row.addWidget(model_btn)
        layout.addLayout(model_row)

        # 待筛选图片目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("待筛选图片目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("待筛选图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 输出目录
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("命中图片输出目录（必填）")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 目标类别
        target_row = QtWidgets.QHBoxLayout()
        target_row.addWidget(QtWidgets.QLabel("目标类别:"))
        self.target_edit = QtWidgets.QLineEdit()
        self.target_edit.setPlaceholderText("类别编号或名称（留空=全部类别）")
        target_row.addWidget(self.target_edit, 1)
        target_row.addStretch()
        layout.addLayout(target_row)

        # 置信度 + 比较方式 + 输出模式
        opt_row = QtWidgets.QHBoxLayout()
        opt_row.addWidget(QtWidgets.QLabel("置信度阈值:"))
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        opt_row.addWidget(self.conf_spin)
        opt_row.addSpacing(16)
        opt_row.addWidget(QtWidgets.QLabel("第二阈值:"))
        self.conf2_spin = QtWidgets.QDoubleSpinBox()
        self.conf2_spin.setRange(0.0, 1.0)
        self.conf2_spin.setSingleStep(0.05)
        self.conf2_spin.setValue(0.75)
        opt_row.addWidget(self.conf2_spin)
        opt_row.addSpacing(16)
        opt_row.addWidget(QtWidgets.QLabel("比较方式:"))
        self.compare_combo = QtWidgets.QComboBox()
        self.compare_combo.addItem("大于", "greater")
        self.compare_combo.addItem("小于", "less")
        self.compare_combo.addItem("等于", "equal")
        self.compare_combo.addItem("区间内", "between")
        self.compare_combo.addItem("区间外", "outside")
        self.compare_combo.currentIndexChanged.connect(self._sync_conf2_state)
        opt_row.addWidget(self.compare_combo)
        opt_row.addSpacing(16)
        opt_row.addWidget(QtWidgets.QLabel("输出模式:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("复制", "copy")
        self.mode_combo.addItem("移动", "move")
        opt_row.addWidget(self.mode_combo)
        opt_row.addSpacing(16)
        self.stretch_check = QtWidgets.QCheckBox("直接拉伸到 320×320（适配 RKNN 等非 letterbox 模型）")
        self.stretch_check.setChecked(False)
        self.stretch_check.setToolTip(
            "勾选后直接拉伸图片到 320×320 再推理（不进行 letterbox 等比缩放+灰边），"
            "适配按固定尺寸直接 resize 训练的模型。"
        )
        opt_row.addWidget(self.stretch_check)
        opt_row.addStretch()
        layout.addLayout(opt_row)

        # 初始化第二阈值启用状态
        self._sync_conf2_state()

        # 历史配置恢复
        self.history_bar = HistoryBar("predict_filter", self._apply_config)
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

    def _pick_model(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "模型文件 (*.pt *.onnx);;所有文件 (*)"
        )
        if path:
            self.model_edit.setText(path)

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择待筛选图片目录")
        if path:
            self.images_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("predict_filter"))

    def _apply_config(self, cfg):
        self.model_edit.setText(cfg.get("model_path", ""))
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))
        self.conf_spin.setValue(float(cfg.get("conf", 0.25)))
        self.conf2_spin.setValue(float(cfg.get("conf2", 0.75)))
        compare = cfg.get("compare", "greater")
        idx = self.compare_combo.findData(compare)
        if idx < 0:
            idx = self.compare_combo.findText(compare)
        if idx >= 0:
            self.compare_combo.setCurrentIndex(idx)
        mode = cfg.get("mode", "copy")
        idx = self.mode_combo.findData(mode)
        if idx < 0:
            idx = self.mode_combo.findText(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.stretch_check.setChecked(bool(cfg.get("stretch", False)))
        self.target_edit.setText(cfg.get("target_class", ""))
        self._sync_conf2_state()

    def _sync_conf2_state(self):
        """区间比较（between / outside）时启用第二阈值，否则禁用。"""
        compare = self.compare_combo.currentData()
        self.conf2_spin.setEnabled(compare in ("between", "outside"))

    def _persist_config(self):
        save_config("predict_filter", {
            "model_path": self.model_edit.text().strip(),
            "images_dir": self.images_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
            "conf": self.conf_spin.value(),
            "conf2": self.conf2_spin.value(),
            "compare": self.compare_combo.currentData(),
            "mode": self.mode_combo.currentData(),
            "stretch": self.stretch_check.isChecked(),
            "target_class": self.target_edit.text().strip(),
        })

    def _start(self):
        model_path = self.model_edit.text().strip()
        images_dir = self.images_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not model_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择模型文件。")
            return
        if not images_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择待筛选图片目录。")
            return
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择输出目录。")
            return

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = PredictFilterWorker(
            model_path=model_path,
            images_dir=images_dir,
            out_dir=out_dir,
            conf=self.conf_spin.value(),
            conf2=self.conf2_spin.value(),
            compare=self.compare_combo.currentData(),
            mode=self.mode_combo.currentData(),
            stretch=self.stretch_check.isChecked(),
            target_class=self.target_edit.text().strip(),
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

    def _on_finished(self, matched, total):
        self.start_btn.setEnabled(True)
        self.progress_bar.setMaximum(total if total else 1)
        self.progress_bar.setValue(total if total else 1)
        QtWidgets.QMessageBox.information(
            self, "完成",
            f"预测筛选完成：共 {total} 张，匹配 {matched} 张。\n详见日志。"
        )
