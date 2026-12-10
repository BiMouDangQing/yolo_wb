"""标签类别删除模块：删除 YOLO 数据集里指定类别的所有框，并重排 class_id。"""

from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal


def load_class_names(labels_dir):
    """读取 labels 目录下的 classes.txt，返回类别名列表；不存在返回 []。"""
    classes_txt = Path(labels_dir) / "classes.txt"
    if classes_txt.is_file():
        try:
            return [
                line.strip()
                for line in classes_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            ]
        except OSError:
            return []
    return []


def resolve_cls(value, class_names):
    """把输入解析成 class_id：纯数字直接当 ID，否则查类别名列表。失败返回 None。"""
    value = (value or "").strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    if value in class_names:
        return class_names.index(value)
    return None


def remap_id(cls, target_id):
    """删除 target_id 后重排 class_id：> target_id 的类别前移一位；等于则返回 None。"""
    if cls == target_id:
        return None
    if cls > target_id:
        return cls - 1
    return cls


def filter_line(line, target_id):
    """处理一行标签：目标类别行返回 None（删除），其余重排 id 后返回。"""
    line = line.rstrip("\n")
    stripped = line.strip()
    if not stripped:
        return line
    parts = stripped.split()
    if not parts:
        return line
    try:
        cls = int(parts[0])
    except ValueError:
        return line
    new_cls = remap_id(cls, target_id)
    if new_cls is None:
        return None
    parts[0] = str(new_cls)
    return " ".join(parts)


class LabelDeleteWorker(QtCore.QThread):
    """后台执行标签类别删除。"""

    log = Signal(str)
    progress = Signal(int, int)      # (当前进度, 总数)
    finished = Signal(int, int)      # (文件数, 变更框数)

    def __init__(self, labels_dir, output_dir, inplace, cls, parent=None):
        super().__init__(parent)
        self.labels_dir = labels_dir
        self.output_dir = output_dir
        self.inplace = inplace
        self.cls = cls

    def run(self):
        labels = Path(self.labels_dir).expanduser()
        if not labels.is_dir():
            self.log.emit(f"labels 目录不存在：{labels}")
            self.finished.emit(0, 0)
            return

        class_names = load_class_names(labels)
        target_id = resolve_cls(self.cls, class_names)
        if target_id is None:
            self.log.emit(f"无法解析类别：{self.cls!r}（可填数字 ID 或 classes.txt 里的类别名）")
            self.finished.emit(0, 0)
            return
        if class_names and target_id >= len(class_names):
            self.log.emit(f"类别 ID {target_id} 越界（classes.txt 共 {len(class_names)} 类）")
            self.finished.emit(0, 0)
            return
        if class_names:
            self.log.emit(f"类别表：{class_names}")
            self.log.emit(f"待删除类别：{class_names[target_id]}（id={target_id}）")

        files = sorted(p for p in labels.rglob("*")
                       if p.is_file() and p.suffix.lower() == ".txt"
                       and p.name != "classes.txt")
        if not files:
            self.log.emit("labels 目录中没有找到 .txt 标签文件。")
            self.finished.emit(0, 0)
            return

        out = None
        if not self.inplace:
            if not str(self.output_dir).strip():
                self.log.emit("输出模式下必须指定输出目录。")
                self.finished.emit(0, 0)
                return
            out = Path(self.output_dir).expanduser()
            out.mkdir(parents=True, exist_ok=True)

        total = len(files)
        file_count = 0
        box_count = 0
        for i, src in enumerate(files):
            self.progress.emit(i + 1, total)
            try:
                raw = src.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                self.log.emit(f"[失败] 无法读取 {src.name}：{exc}")
                continue

            lines = raw.splitlines()
            new_lines = []
            changed = 0
            for line in lines:
                new_line = filter_line(line, target_id)
                if new_line is None:
                    changed += 1
                    continue
                new_lines.append(new_line)
                old_parts = line.split()
                new_parts = new_line.split()
                if old_parts and new_parts and old_parts[0] != new_parts[0]:
                    changed += 1

            if self.inplace:
                dst = src
            else:
                dst = out / src.name
            try:
                dst.write_text("\n".join(new_lines) + ("\n" if raw.endswith("\n") else ""),
                               encoding="utf-8")
            except OSError as exc:
                self.log.emit(f"[失败] 无法写入 {dst.name}：{exc}")
                continue

            file_count += 1
            box_count += changed
            self.log.emit(f"[{i + 1}/{total}] {src.name}：{changed} 框变更")

        # 更新 classes.txt
        if class_names:
            new_names = [n for i, n in enumerate(class_names) if i != target_id]
            classes_out = (out if out is not None else labels) / "classes.txt"
            classes_out.write_text("\n".join(new_names) + ("\n" if new_names else ""),
                                   encoding="utf-8")
            self.log.emit(f"新类别列表：{new_names}")

        self.log.emit(f"\n完成：处理 {file_count} 个文件，变更 {box_count} 个框。")
        self.finished.emit(file_count, box_count)


class LabelDeleteModule(QtWidgets.QWidget):
    MODULE_TITLE = "标签删除"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "删除 YOLO 数据集里指定类别的所有框，并自动重排 class_id。\n"
            "可填「类别名称」（如 1-LightBruise）或「数字 ID」（如 1），\n"
            "会自动读 labels 目录下的 classes.txt 解析；删除后该类别之后的 id 前移。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # labels 目录
        lbl_row = QtWidgets.QHBoxLayout()
        lbl_row.addWidget(QtWidgets.QLabel("labels 目录:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("YOLO 标签文件夹（必填）")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 待删除类别
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("待删除类别:"))
        self.cls_combo = QtWidgets.QComboBox()
        self.cls_combo.setEditable(True)
        self.cls_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.cls_combo.setMinimumWidth(200)
        self.cls_combo.setToolTip("类别名称（如 1-LightBruise）或数字 ID（如 1）")
        cls_row.addWidget(self.cls_combo)
        cls_row.addStretch()
        layout.addLayout(cls_row)

        # 输出方式
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("输出方式:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("原地修改（覆盖原文件）", "inplace")
        self.mode_combo.addItem("输出到新目录", "copy")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # 输出目录（仅输出模式）
        self.out_row = QtWidgets.QHBoxLayout()
        self.out_row.addWidget(QtWidgets.QLabel("输出目录:"))
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText("删除后的标签保存位置（输出模式必填）")
        self.out_row.addWidget(self.output_edit, 1)
        self.out_btn = QtWidgets.QPushButton("浏览")
        self.out_btn.clicked.connect(self._pick_output)
        self.out_row.addWidget(self.out_btn)
        layout.addLayout(self.out_row)

        # 历史配置恢复
        self.history_bar = HistoryBar("label_delete", self._apply_config)
        layout.addWidget(self.history_bar)

        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 开始按钮
        self.start_btn = QtWidgets.QPushButton("开始删除")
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

    def _pick_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.output_edit.setText(path)

    def _on_mode_changed(self):
        inplace = self.mode_combo.currentData() == "inplace"
        self.out_row.itemAt(0).widget().setEnabled(not inplace)
        self.output_edit.setEnabled(not inplace)
        for i in range(1, self.out_row.count()):
            w = self.out_row.itemAt(i).widget()
            if w is not None:
                w.setEnabled(not inplace)

    def _restore_config(self):
        self._apply_config(load_config("label_delete"))

    def _apply_config(self, cfg):
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.output_edit.setText(cfg.get("output_dir", ""))
        self.cls_combo.setEditText(str(cfg.get("cls", "")))
        mode = cfg.get("mode", "inplace")
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        labels_dir = cfg.get("labels_dir", "")
        if labels_dir:
            self._load_class_names(labels_dir)

    def _persist_config(self):
        save_config("label_delete", {
            "labels_dir": self.labels_edit.text().strip(),
            "output_dir": self.output_edit.text().strip(),
            "cls": self.cls_combo.currentText().strip(),
            "mode": self.mode_combo.currentData(),
        })

    def _start(self):
        labels_dir = self.labels_edit.text().strip()
        if not labels_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 labels 目录。")
            return
        cls = self.cls_combo.currentText().strip()
        if not cls:
            QtWidgets.QMessageBox.warning(self, "提示", "请填写待删除类别（名称或 ID）。")
            return

        inplace = self.mode_combo.currentData() == "inplace"
        output_dir = self.output_edit.text().strip()
        if not inplace and not output_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "输出模式下请选择输出目录。")
            return

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = LabelDeleteWorker(
            labels_dir=labels_dir,
            output_dir=output_dir,
            inplace=inplace,
            cls=cls,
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

    def _on_finished(self, count, boxes):
        self.start_btn.setEnabled(True)
        QtWidgets.QMessageBox.information(
            self, "完成", f"删除完成：{count} 个文件，变更 {boxes} 个框。"
        )
