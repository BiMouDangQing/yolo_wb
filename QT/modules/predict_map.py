"""模型预测映射模块：导入模型 → 批量推理 → 把预测框（可选叠加真实标签）绘制到图片上。

复用 tools/predict_map.py 的 map_images() 核心，后台 QThread 执行，避免阻塞界面。

功能：
    - 导入 YOLO 模型对图片批量推理，绘制预测框（绿色，含置信度）
    - 可选叠加真实标签（红色：检测框 / 分割多边形）做对比
    - 类别名可能为中文，绘制走 PIL + 中文字体
    - 完成后并排预览 [原图 | 绘制结果图]
"""

from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules._preview import PreviewBrowser, make_thumb_bgr
from qt_binding import QtCore, QtGui, QtWidgets, Signal

import importlib.util

# 项目根/tools：QT/modules/predict_map.py -> parents[2] 即项目根目录
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    """按文件名加载 tools 目录下的模块，避免与第三方同名模块冲突。"""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PredictMapWorker(QtCore.QThread):
    """后台执行模型预测映射。"""

    log = Signal(str)
    progress = Signal(int, int)       # (当前进度, 总数)
    previews = Signal(object, object)  # (缩略图对列表, 说明列表)
    finished = Signal(int, int)       # (成功数, 失败数)

    def __init__(self, model_path, images_dir, out_dir, conf, labels_dir,
                 stretch=False, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.images_dir = images_dir
        self.out_dir = out_dir
        self.conf = conf
        self.labels_dir = labels_dir
        self.stretch = stretch

    def run(self):
        mod = _load_tools_module("predict_map")
        try:
            stats = mod.map_images(
                model_path=self.model_path,
                images_dir=self.images_dir,
                out_dir=self.out_dir,
                conf=self.conf,
                labels_dir=self.labels_dir,
                stretch=self.stretch,
                log=self.log.emit,
                progress=self.progress.emit,
            )
        except SystemExit as exc:
            self.log.emit(f"无法完成预测映射：{exc}")
            self.finished.emit(0, 0)
            return
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"预测映射异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 0)
            return

        self._build_previews()

        self.finished.emit(stats["ok"], stats["fail"])

    def _build_previews(self):
        """抽前 200 张生成 [原图 | 绘制结果图] 缩略图对。"""
        pl = _load_tools_module("predict_labels")
        vis = _load_tools_module("visualize")

        try:
            files = pl.find_images(self.images_dir)
        except Exception:  # noqa: BLE001
            return
        if not files:
            return

        images = Path(self.images_dir).expanduser()
        out = Path(self.out_dir).expanduser()
        labels = Path(self.labels_dir).expanduser() if self.labels_dir else None

        try:
            model = pl.load_model(self.model_path)
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"预览模型加载失败：{exc}")
            return

        thumbs = []
        labels_list = []
        for img_path in files[:200]:
            rel = img_path.relative_to(images)
            src_img = vis.imread_unicode(img_path)
            dst_img = vis.imread_unicode(out / rel)
            if src_img is None or dst_img is None:
                continue

            n = 0
            try:
                if self.stretch:
                    result = pl.predict_stretch(model, str(img_path), conf=self.conf)
                else:
                    result = model(str(img_path), conf=self.conf, verbose=False)[0]
                n = len(pl.result_to_boxes(result))
            except Exception:  # noqa: BLE001
                pass

            m = 0
            if labels is not None:
                lbl = labels / rel.with_suffix(".txt")
                if lbl.is_file():
                    m = len(vis.parse_label_file(lbl))

            thumbs.append((make_thumb_bgr(src_img), make_thumb_bgr(dst_img)))
            labels_list.append(f"{img_path.name}（预测 {n} 框 / 真实 {m} 标签）")

        if thumbs:
            self.previews.emit(thumbs, labels_list)


class PredictMapModule(QtWidgets.QWidget):
    MODULE_TITLE = "预测映射"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "导入一个模型，把预测结果（框 + 置信度）绘制到图片上。\n"
            "可选叠加真实标签（红色）做对比：检测框画矩形、分割画多边形；\n"
            "预测框为绿色，类别名可能为中文，绘制走 PIL 中文字体。"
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

        # 图片目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("图片目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("待绘制图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 输出目录
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("绘制结果输出目录（必填）")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 置信度
        conf_row = QtWidgets.QHBoxLayout()
        conf_row.addWidget(QtWidgets.QLabel("置信度阈值:"))
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        conf_row.addWidget(self.conf_spin)
        conf_row.addSpacing(16)
        self.stretch_check = QtWidgets.QCheckBox("直接拉伸到 320×320（适配 RKNN 等非 letterbox 模型）")
        self.stretch_check.setChecked(False)
        self.stretch_check.setToolTip(
            "勾选后直接拉伸图片到 320×320 再推理（不进行 letterbox 等比缩放+灰边），"
            "适配按固定尺寸直接 resize 训练的模型。"
        )
        conf_row.addWidget(self.stretch_check)
        conf_row.addStretch()
        layout.addLayout(conf_row)

        # 标签文件夹（可选）
        labels_row = QtWidgets.QHBoxLayout()
        labels_row.addWidget(QtWidgets.QLabel("标签文件夹:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("留空则不叠加真实标签")
        labels_row.addWidget(self.labels_edit, 1)
        labels_btn = QtWidgets.QPushButton("浏览")
        labels_btn.clicked.connect(self._pick_labels)
        labels_row.addWidget(labels_btn)
        layout.addLayout(labels_row)
        labels_hint = QtWidgets.QLabel("提示：留空则不叠加真实标签。")
        labels_hint.setStyleSheet("color:#8A9186; font-size:12px;")
        labels_hint.setWordWrap(True)
        layout.addWidget(labels_hint)

        # 翻页预览（原图 / 绘制结果图）
        self.browser = PreviewBrowser(dual=True)
        layout.addWidget(self.browser)

        # 历史配置恢复
        self.history_bar = HistoryBar("predict_map", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始映射")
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
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图片目录")
        if path:
            self.images_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标签文件夹")
        if path:
            self.labels_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("predict_map"))

    def _apply_config(self, cfg):
        self.model_edit.setText(cfg.get("model_path", ""))
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))
        self.conf_spin.setValue(float(cfg.get("conf", 0.25)))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.stretch_check.setChecked(bool(cfg.get("stretch", False)))

    def _persist_config(self):
        save_config("predict_map", {
            "model_path": self.model_edit.text().strip(),
            "images_dir": self.images_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
            "conf": self.conf_spin.value(),
            "labels_dir": self.labels_edit.text().strip(),
            "stretch": self.stretch_check.isChecked(),
        })

    def _start(self):
        model_path = self.model_edit.text().strip()
        images_dir = self.images_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not model_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择模型文件。")
            return
        if not images_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择图片目录。")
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

        self._worker = PredictMapWorker(
            model_path=model_path,
            images_dir=images_dir,
            out_dir=out_dir,
            conf=self.conf_spin.value(),
            labels_dir=self.labels_edit.text().strip(),
            stretch=self.stretch_check.isChecked(),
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
                f"预测映射完成：成功 {ok} 张，失败 {fail} 张。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成",
                f"预测映射完成：成功 {ok} 张。\n请翻页查看 [原图 | 绘制结果] 预览。"
            )
