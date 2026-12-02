"""视频抽帧模块：按指定间隔（秒）从视频抽取帧，输出为图片。

复用 tools/video_extract.py 的 extract_frames() 核心，后台 QThread 执行。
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


class VideoExtractWorker(QtCore.QThread):
    """后台执行视频抽帧。"""

    log = Signal(str)
    progress = Signal(int, int)
    previews = Signal(object, object)
    finished = Signal(int, int, int)  # (抽帧总数, 失败视频数, 处理视频数)

    def __init__(self, input_path, out_dir, interval, fmt, prefix, parent=None):
        super().__init__(parent)
        self.input_path = input_path
        self.out_dir = out_dir
        self.interval = interval
        self.fmt = fmt
        self.prefix = prefix

    def run(self):
        mod = _load_tools_module("video_extract")
        videos = mod.find_videos(self.input_path)
        if not videos:
            self.log.emit(f"没有找到视频：{self.input_path}")
            self.finished.emit(0, 0, 0)
            return

        total_saved = 0
        failed = 0
        thumbs = []
        thumb_labels = []

        for v in videos:
            self.log.emit(f"处理视频：{v.name}")
            result = mod.extract_frames(
                v, self.out_dir, interval=self.interval, fmt=self.fmt,
                prefix=self.prefix, log=self.log.emit, progress=self.progress.emit,
            )
            if result is None:
                failed += 1
                continue
            saved, frame_count, duration, width, height = result
            total_saved += saved
            self.log.emit(f"  → 保存 {saved} 张（时长 {duration:.1f}s，"
                          f"{width}x{height}，间隔 {self.interval}s）")

            # 预览（每视频最多抽样 12 张）
            if saved > 0:
                imgs = sorted(Path(self.out_dir).glob(f"{self.prefix}{v.stem}_*.{self.fmt}"))
                for img in imgs[:12]:
                    try:
                        bgr = self._imread(str(img))
                        if bgr is not None:
                            thumbs.append(make_thumb_bgr(bgr))
                            thumb_labels.append(f"{v.stem}: {img.name}")
                    except Exception:  # noqa: BLE001
                        pass

        self.log.emit(f"\n完成：共 {len(videos)} 个视频，抽帧 {total_saved} 张，"
                      f"失败 {failed} 个。")
        if thumbs:
            self.previews.emit(thumbs, thumb_labels)
        self.finished.emit(total_saved, failed, len(videos))

    @staticmethod
    def _imread(path):
        import cv2
        import numpy as np
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)


class VideoExtractModule(QtWidgets.QWidget):
    MODULE_TITLE = "视频抽帧"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "输入一个视频（或视频文件夹），按指定间隔（秒）每隔 x 秒抽一帧，\n"
            "输出为图片到指定目录。可设置输出格式与文件名前缀。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 输入
        in_row = QtWidgets.QHBoxLayout()
        in_row.addWidget(QtWidgets.QLabel("输入视频:"))
        self.input_edit = QtWidgets.QLineEdit()
        self.input_edit.setPlaceholderText("视频文件或视频文件夹")
        in_row.addWidget(self.input_edit, 1)
        in_dir_btn = QtWidgets.QPushButton("文件夹")
        in_dir_btn.clicked.connect(self._pick_input_dir)
        in_row.addWidget(in_dir_btn)
        in_file_btn = QtWidgets.QPushButton("文件")
        in_file_btn.clicked.connect(self._pick_input_file)
        in_row.addWidget(in_file_btn)
        layout.addLayout(in_row)

        # 输出
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("抽帧图片输出目录")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 参数
        param_row = QtWidgets.QHBoxLayout()
        param_row.addWidget(QtWidgets.QLabel("抽帧间隔（秒）:"))
        self.interval_spin = QtWidgets.QDoubleSpinBox()
        self.interval_spin.setRange(0.1, 3600.0)
        self.interval_spin.setSingleStep(0.5)
        self.interval_spin.setValue(5.0)
        param_row.addWidget(self.interval_spin)
        param_row.addSpacing(16)
        param_row.addWidget(QtWidgets.QLabel("输出格式:"))
        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItem("JPG", "jpg")
        self.fmt_combo.addItem("PNG", "png")
        self.fmt_combo.addItem("BMP", "bmp")
        param_row.addWidget(self.fmt_combo)
        param_row.addSpacing(16)
        param_row.addWidget(QtWidgets.QLabel("文件名前缀:"))
        self.prefix_edit = QtWidgets.QLineEdit()
        self.prefix_edit.setText("frame_")
        self.prefix_edit.setMaximumWidth(120)
        param_row.addWidget(self.prefix_edit)
        param_row.addStretch()
        layout.addLayout(param_row)

        # 预览
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置
        self.history_bar = HistoryBar("video_extract", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始抽帧")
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

    def _pick_input_dir(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择视频文件夹")
        if path:
            self.input_edit.setText(path)

    def _pick_input_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm *.m4v *.mpg *.mpeg *.dav);;所有文件 (*)"
        )
        if path:
            self.input_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("video_extract"))

    def _apply_config(self, cfg):
        self.input_edit.setText(cfg.get("input_path", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))
        self.interval_spin.setValue(float(cfg.get("interval", 5.0)))
        fmt = cfg.get("format", "jpg")
        idx = self.fmt_combo.findData(fmt)
        if idx >= 0:
            self.fmt_combo.setCurrentIndex(idx)
        self.prefix_edit.setText(cfg.get("prefix", "frame_"))

    def _persist_config(self):
        save_config("video_extract", {
            "input_path": self.input_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
            "interval": self.interval_spin.value(),
            "format": self.fmt_combo.currentData(),
            "prefix": self.prefix_edit.text().strip(),
        })

    def _start(self):
        input_path = self.input_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not input_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择输入视频。")
            return
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择输出目录。")
            return
        if self.interval_spin.value() <= 0:
            QtWidgets.QMessageBox.warning(self, "提示", "抽帧间隔必须大于 0 秒。")
            return

        self._persist_config()
        self.log_view.clear()
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = VideoExtractWorker(
            input_path=input_path,
            out_dir=out_dir,
            interval=self.interval_spin.value(),
            fmt=self.fmt_combo.currentData(),
            prefix=self.prefix_edit.text().strip(),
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

    def _on_finished(self, saved, failed, total_videos):
        self.start_btn.setEnabled(True)
        if failed:
            QtWidgets.QMessageBox.warning(
                self, "完成（含失败）",
                f"抽帧完成：共 {total_videos} 个视频，抽帧 {saved} 张，失败 {failed} 个。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成",
                f"抽帧完成：共 {total_videos} 个视频，抽帧 {saved} 张。"
            )
