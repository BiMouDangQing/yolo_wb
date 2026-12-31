"""模型预测标注模块：导入模型 → 对图片批量推理 → 生成标签。

复用 tools/predict_labels.py 的 convert() 核心，后台 QThread 执行，避免阻塞界面。

功能：
    - 导入 YOLO 模型（检测 / 分割）批量推理
    - 输出格式可选：YOLO 检测框 / YOLO 分割多边形 / COCO JSON
    - 开关「分割模型输出检测框」：即使导入分割模型，也输出目标检测框标签
    - 目标类别过滤：只预测/输出指定类别（编号或名称），留空=全部类别
"""

from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules._preview import PreviewBrowser, make_thumb_bgr
from qt_binding import QtCore, QtGui, QtWidgets, Signal

import importlib.util

# 项目根/tools：QT/modules/predict_labels.py -> parents[2] 即项目根目录
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    """按文件名加载 tools 目录下的模块，避免与第三方同名模块冲突。"""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def imread_unicode(path):
    """读取图片（支持中文等非 ASCII 路径）。"""
    import cv2
    import numpy as np
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class PredictLabelsWorker(QtCore.QThread):
    """后台执行模型推理标注。"""

    log = Signal(str)
    progress = Signal(int, int)       # (当前进度, 总数)
    previews = Signal(object, object)  # (缩略图列表, 说明列表)
    finished = Signal(int, int)       # (成功数, 失败数)

    def __init__(self, model_path, images_dir, out_dir, fmt, conf,
                 seg_as_detect, stretch=False, target_class="", parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.images_dir = images_dir
        self.out_dir = out_dir
        self.fmt = fmt
        self.conf = conf
        self.seg_as_detect = seg_as_detect
        self.stretch = stretch
        self.target_class = target_class

    def run(self):
        mod = _load_tools_module("predict_labels")
        try:
            stats = mod.convert(
                model_path=self.model_path,
                images_dir=self.images_dir,
                out_dir=self.out_dir,
                fmt=self.fmt,
                conf=self.conf,
                seg_as_detect=self.seg_as_detect,
                stretch=self.stretch,
                target_class=self.target_class,
                log=self.log.emit,
                progress=self.progress.emit,
            )
        except SystemExit as exc:
            self.log.emit(f"无法完成预测标注：{exc}")
            self.finished.emit(0, 0)
            return
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"预测标注异常终止：{type(exc).__name__}: {exc}")
            self.finished.emit(0, 0)
            return

        # 生成预览（抽样前 200 张，绘制检测框/分割结果到图上）
        self._build_previews(mod)

        self.finished.emit(stats["ok"], stats["fail"])

    def _build_previews(self, mod):
        try:
            images = mod.find_images(self.images_dir)
        except Exception:  # noqa: BLE001
            return
        if not images:
            return

        thumbs = []
        labels = []
        from tools.predict_labels import load_model, model_is_seg, \
            result_to_boxes, result_to_polygons, polygons_to_boxes, _keep_target

        try:
            model = load_model(self.model_path)
            is_seg = model_is_seg(model)
            names = mod._names_to_dict(getattr(model, "names", {}))
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"预览模型加载失败：{exc}")
            return

        import cv2
        for img_path in images[:200]:
            try:
                if self.stretch:
                    result = mod.predict_stretch(model, str(img_path), conf=self.conf)
                else:
                    result = model(str(img_path), conf=self.conf, verbose=False)[0]
            except Exception:  # noqa: BLE001
                continue
            h, w = result.orig_shape[:2]
            img = imread_unicode(img_path)
            if img is None:
                continue

            if is_seg and not self.seg_as_detect:
                polys = result_to_polygons(result)
                polys = _keep_target(polys, names, self.target_class)
                for cls, pts, _conf in polys:
                    pts_int = []
                    for i in range(0, len(pts), 2):
                        pts_int.append((int(pts[i]), int(pts[i + 1])))
                    if len(pts_int) >= 3:
                        import numpy as np
                        arr = np.array(pts_int, dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(img, [arr], True, (0, 255, 0), 1)
                name_hint = f"{len(polys)} 个分割"
            else:
                if is_seg and self.seg_as_detect:
                    boxes = polygons_to_boxes(result_to_polygons(result))
                else:
                    boxes = result_to_boxes(result)
                boxes = _keep_target(boxes, names, self.target_class)
                for cls, x1, y1, x2, y2, _conf in boxes:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 255, 0), 1)
                    nm = names.get(cls, str(cls))
                    cv2.putText(img, nm, (int(x1), max(10, int(y1) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                name_hint = f"{len(boxes)} 个检测框"

            thumbs.append(make_thumb_bgr(img))
            labels.append(f"{img_path.name}（{name_hint}）")

        if thumbs:
            self.previews.emit(thumbs, labels)


class PredictLabelsModule(QtWidgets.QWidget):
    MODULE_TITLE = "预测标注"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "导入一个模型，对图片批量推理自动生成标签。\n"
            "支持输出 YOLO 检测框 / YOLO 分割多边形 / COCO JSON；\n"
            "分割模型也可开启「输出检测框」开关，把分割结果转成目标检测框。"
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

        # images 目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("待推理图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 输出目录
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("标签输出目录（必填）")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 输出格式 + 置信度
        fmt_row = QtWidgets.QHBoxLayout()
        fmt_row.addWidget(QtWidgets.QLabel("输出格式:"))
        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItem("YOLO 检测框（class cx cy w h）", "yolo")
        self.fmt_combo.addItem("YOLO 分割多边形（class x1 y1 x2 y2 ...）", "yolo-seg")
        self.fmt_combo.addItem("COCO JSON", "coco")
        fmt_row.addWidget(self.fmt_combo)
        fmt_row.addSpacing(16)
        fmt_row.addWidget(QtWidgets.QLabel("置信度 conf:"))
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        fmt_row.addWidget(self.conf_spin)
        fmt_row.addStretch()
        layout.addLayout(fmt_row)

        # 目标类别过滤
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("目标类别:"))
        self.target_class_edit = QtWidgets.QLineEdit()
        self.target_class_edit.setPlaceholderText("类别编号或名称（留空=全部类别）")
        cls_row.addWidget(self.target_class_edit, 1)
        cls_row.addStretch()
        layout.addLayout(cls_row)

        # 分割模型输出检测框开关
        opt_row = QtWidgets.QHBoxLayout()
        self.seg_detect_check = QtWidgets.QCheckBox("分割模型输出检测框（取 mask 外接矩形）")
        self.seg_detect_check.setChecked(False)
        self.seg_detect_check.setToolTip(
            "导入的是分割模型时，勾选后不输出多边形，而是把每个分割结果转成外接矩形检测框。"
        )
        opt_row.addWidget(self.seg_detect_check)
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

        # 预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置恢复
        self.history_bar = HistoryBar("predict_labels", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始预测")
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
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("predict_labels"))

    def _apply_config(self, cfg):
        self.model_edit.setText(cfg.get("model_path", ""))
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))
        fmt = cfg.get("format", "yolo")
        idx = self.fmt_combo.findData(fmt)
        if idx >= 0:
            self.fmt_combo.setCurrentIndex(idx)
        self.conf_spin.setValue(float(cfg.get("conf", 0.25)))
        self.target_class_edit.setText(cfg.get("target_class", ""))
        self.seg_detect_check.setChecked(bool(cfg.get("seg_as_detect", False)))
        self.stretch_check.setChecked(bool(cfg.get("stretch", False)))

    def _persist_config(self):
        save_config("predict_labels", {
            "model_path": self.model_edit.text().strip(),
            "images_dir": self.images_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
            "format": self.fmt_combo.currentData(),
            "conf": self.conf_spin.value(),
            "target_class": self.target_class_edit.text().strip(),
            "seg_as_detect": self.seg_detect_check.isChecked(),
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
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 images 目录。")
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

        self._worker = PredictLabelsWorker(
            model_path=model_path,
            images_dir=images_dir,
            out_dir=out_dir,
            fmt=self.fmt_combo.currentData(),
            conf=self.conf_spin.value(),
            target_class=self.target_class_edit.text().strip(),
            seg_as_detect=self.seg_detect_check.isChecked(),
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
                f"预测标注完成：成功 {ok} 张，失败 {fail} 张。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成",
                f"预测标注完成：成功 {ok} 张。\n请翻页查看带框预览。"
            )
