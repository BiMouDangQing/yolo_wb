"""视频处理模块：把 DAV（海康威视录像）批量转成 MP4，并检测丢帧。

复用 tools/video_process.py 的 convert_dav() 核心，后台 QThread 执行。
"""

import importlib.util
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load_tools_module(name):
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class VideoProcessWorker(QtCore.QThread):
    """后台执行视频转 MP4 + 丢帧检测。"""

    log = Signal(str)
    progress = Signal(int, int)   # (当前进度, 总数)
    finished = Signal(int, int)   # (成功数, 失败数)

    def __init__(self, input_path, out_dir, parent=None):
        super().__init__(parent)
        self.input_path = input_path
        self.out_dir = out_dir

    def run(self):
        mod = _load_tools_module("video_process")
        videos = mod.find_videos(self.input_path)
        if not videos:
            self.log.emit(f"没有找到视频：{self.input_path}")
            self.finished.emit(0, 0)
            return

        ok_count = 0
        fail_count = 0
        for v in videos:
            self.log.emit(f"处理视频：{v.name}")
            result = mod.convert_dav(v, self.out_dir, log=self.log.emit,
                                     progress=self.progress.emit)
            if result is None or not result.get("ok"):
                fail_count += 1
                continue
            ok_count += 1
            r = result
            if r["lost_frames"] > 0:
                self.log.emit(f"  → {r['written_frames']}/{r['readable_frames']} 帧，"
                              f"坏帧 {r['bad_frames']}，尾段缺失 {r['truncated_frames']}，"
                              f"共丢帧 {r['lost_frames']}（{r['lost_ratio'] * 100:.2f}%）")
            else:
                self.log.emit(f"  → 完整 {r['written_frames']} 帧，无丢帧")
            self.log.emit(f"  输出：{r['out_path']}")

        self.log.emit(f"\n完成：转换 {ok_count} 个，失败 {fail_count} 个。")
        self.finished.emit(ok_count, fail_count)


class VideoProcessModule(QtWidgets.QWidget):
    MODULE_TITLE = "视频处理"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "把 DAV（海康威视录像）批量转成常规 MP4，并检测丢帧。\n"
            "可输入单个视频文件或整个文件夹（递归扫描 .dav）；\n"
            "转换后逐帧核对声明帧数与实际写出帧数，报告丢失帧。"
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
        self.out_edit.setPlaceholderText("转换后的 MP4 保存目录")
        out_row.addWidget(self.out_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_out)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 历史配置
        self.history_bar = HistoryBar("video_process", self._apply_config)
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

    def _pick_input_dir(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择视频文件夹")
        if path:
            self.input_edit.setText(path)

    def _pick_input_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.dav *.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm *.m4v *.mpg *.mpeg);;所有文件 (*)"
        )
        if path:
            self.input_edit.setText(path)

    def _pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.out_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("video_process"))

    def _apply_config(self, cfg):
        self.input_edit.setText(cfg.get("input_path", ""))
        self.out_edit.setText(cfg.get("out_dir", ""))

    def _persist_config(self):
        save_config("video_process", {
            "input_path": self.input_edit.text().strip(),
            "out_dir": self.out_edit.text().strip(),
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

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = VideoProcessWorker(
            input_path=input_path,
            out_dir=out_dir,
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
                f"转换完成：成功 {ok} 个，失败 {fail} 个。\n详见日志。"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "完成", f"转换完成：成功 {ok} 个。"
            )
