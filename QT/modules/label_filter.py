"""标签筛选模块：按图片清单，把匹配到的标签抽取到空目录。

典型用途：手头有一个图片文件夹（可能只是大目录里挑出来的一部分）和一个
完整的 labels 文件夹，想把「这批图片对应的标签」单独抽出来，交给训练脚本。

匹配规则与「图片提取」完全一致（复用 find_label_in_dir）：
    1. labels 目录下按相对路径同名，层级越深越优先；
    2. 兜底按文件名同名。
标签支持 .txt（YOLO）与 .json（如 ISAT），只移动标签，不动图片本身。
同一张图片若两种格式都有，两个都移动，并共用同一主名以保持配对。
"""

import shutil
from pathlib import Path

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from modules.extract import (
    find_images, find_labels_in_dir, label_candidates, unique_name,
)
from qt_binding import QtCore, QtGui, QtWidgets, Signal

# 标签格式，顺序即优先级：同一张图片同时存在 .txt 与 .json 时取 .txt（YOLO 原生）
LABEL_EXTS = (".txt", ".json")


def _is_inside(child, parent):
    """child 是否位于 parent 内部（不含相等）。"""
    try:
        child, parent = Path(child).resolve(), Path(parent).resolve()
    except OSError:
        return False
    return child != parent and parent in child.parents


def count_entries(path):
    """目录下条目数；不存在或读不到返回 0。"""
    try:
        return sum(1 for _ in Path(path).iterdir())
    except OSError:
        return 0


class LabelFilterWorker(QtCore.QThread):
    """后台执行标签筛选，避免阻塞界面。"""

    log = Signal(str)
    progress = Signal(int, int)      # (当前进度, 总数)
    finished = Signal(int, int, int)  # (移动数, 缺标签数, 失败数)

    def __init__(self, images_dir, labels_dir, output_dir, recursive, keep_structure,
                 parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.output_dir = output_dir
        self.recursive = recursive
        self.keep_structure = keep_structure
        # 异常终止时界面要能说明原因；正常结束保持 None
        self.error_message = None
        self.moved = self.missing = self.failed = 0

    def run(self):
        """兜底包装：任何未预期异常都要让界面恢复，并给出可读原因。"""
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001
            self.error_message = f"{type(exc).__name__}: {exc}"
            self.log.emit(f"筛选过程异常终止：{self.error_message}")
            if self.moved or self.missing or self.failed:
                self.log.emit(
                    f"已处理：移动 {self.moved} 个，缺标签 {self.missing} 张，"
                    f"失败 {self.failed} 个（已移动的标签已在目标文件夹）"
                )
        finally:
            self.finished.emit(self.moved, self.missing, self.failed)

    @staticmethod
    def _moved_elsewhere(moved, labels_dir, img, images_dir):
        """图片的标签是否已被前面的图片移走；返回其目标名，否则 None。

        移动模式下同一标签只能成功一次，后命中的图片若不说明原因，
        会显示成「缺标签」，让用户误以为源数据缺失。
        """
        for cand in label_candidates(labels_dir, img, images_dir, exts=LABEL_EXTS):
            name = moved.get(str(cand))
            if name:
                return name
        return None

    def _run(self):
        images_dir = Path(self.images_dir).expanduser()
        labels_dir = Path(self.labels_dir).expanduser()
        out = Path(self.output_dir).expanduser()

        if not images_dir.is_dir():
            self.log.emit(f"图片文件夹不存在：{images_dir}")
            return
        if not labels_dir.is_dir():
            self.log.emit(f"标签文件夹不存在：{labels_dir}")
            return

        images = find_images(images_dir, recursive=self.recursive)
        if not images:
            self.log.emit("图片文件夹中没有找到图片。")
            return

        out.mkdir(parents=True, exist_ok=True)
        total = len(images)
        self.log.emit(f"共 {total} 张图片，开始匹配标签…")

        used_by_dir = {}
        moved_labels = {}
        for i, img in enumerate(images, 1):
            self.progress.emit(i, total)
            found = find_labels_in_dir(labels_dir, img, images_dir, exts=LABEL_EXTS)
            if not found:
                earlier = self._moved_elsewhere(moved_labels, labels_dir, img, images_dir)
                if earlier:
                    self.log.emit(
                        f"[{i}/{total}] [已移走] {img.name} 的标签已为另一张同名图片"
                        f"移动过（作为 {earlier}），源文件不在了"
                    )
                else:
                    self.missing += 1
                    self.log.emit(f"[{i}/{total}] [缺标签] {img.name}")
                continue

            if self.keep_structure:
                dst_dir = out / img.relative_to(images_dir).parent
                dst_dir.mkdir(parents=True, exist_ok=True)
            else:
                dst_dir = out
            used = used_by_dir.setdefault(str(dst_dir), set())

            # 同一张图片的多个标签（a.txt / a.json）共用刚申请到的主名，
            # 否则第二个会被当成冲突改名成 a_1.json，破坏与图片的配对关系。
            stem = Path(unique_name(found[0].name, used)).stem
            for lbl in found:
                dst = dst_dir / f"{stem}{lbl.suffix}"

                try:
                    shutil.move(str(lbl), str(dst))
                except OSError as exc:
                    self.failed += 1
                    self.log.emit(f"[{i}/{total}] [失败] {lbl.name}：{exc}")
                    continue

                self.moved += 1
                moved_labels[str(lbl)] = dst.name
                self.log.emit(f"[{i}/{total}] {lbl.name} → {dst.name}")

        self.log.emit(
            f"\n完成：共 {total} 张图片，移动标签 {self.moved} 个，"
            f"缺标签 {self.missing} 张，失败 {self.failed} 个。\n目标文件夹：{out}"
        )


class LabelFilterModule(QtWidgets.QWidget):
    MODULE_TITLE = "标签筛选"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "按图片清单抽取标签：扫描「图片文件夹」里的所有图片，\n"
            "到「标签文件夹」里找出与图片同名的标签（.txt / .json），移动到「输出文件夹」。\n"
            "标签是移动而非复制：源标签会从「标签文件夹」消失，图片本身不受影响。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 图片文件夹
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("图片文件夹:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("要筛选标签的图片所在文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 标签文件夹
        lbl_row = QtWidgets.QHBoxLayout()
        lbl_row.addWidget(QtWidgets.QLabel("标签文件夹:"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("完整标签所在文件夹（必填）")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 输出文件夹
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("输出文件夹:"))
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText("存放筛选结果的空文件夹（必填）")
        out_row.addWidget(self.output_edit, 1)
        out_btn = QtWidgets.QPushButton("浏览")
        out_btn.clicked.connect(self._pick_output)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        # 选项
        opt_row = QtWidgets.QHBoxLayout()
        self.recursive_check = QtWidgets.QCheckBox("递归扫描子文件夹")
        self.recursive_check.setChecked(True)
        self.recursive_check.setToolTip("关闭时只扫描图片文件夹顶层")
        opt_row.addWidget(self.recursive_check)
        opt_row.addSpacing(16)
        self.structure_check = QtWidgets.QCheckBox("保留子文件夹结构")
        self.structure_check.setChecked(False)
        self.structure_check.setToolTip(
            "开启时输出目录按图片的相对路径分层；关闭时全部平铺"
        )
        opt_row.addWidget(self.structure_check)
        opt_row.addStretch()
        layout.addLayout(opt_row)

        # 历史配置恢复
        self.history_bar = HistoryBar("label_filter", self._apply_config)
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
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if path:
            self.images_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标签文件夹")
        if path:
            self.labels_edit.setText(path)

    def _pick_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if path:
            self.output_edit.setText(path)

    def _restore_config(self):
        self._apply_config(load_config("label_filter"))

    def _apply_config(self, cfg):
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.output_edit.setText(cfg.get("output_dir", ""))
        self.recursive_check.setChecked(bool(cfg.get("recursive", True)))
        self.structure_check.setChecked(bool(cfg.get("keep_structure", False)))

    def _persist_config(self):
        save_config("label_filter", {
            "images_dir": self.images_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "output_dir": self.output_edit.text().strip(),
            "recursive": self.recursive_check.isChecked(),
            "keep_structure": self.structure_check.isChecked(),
        })

    def _validate(self, images_dir, labels_dir, output_dir):
        """返回错误提示文本；通过校验返回 None。"""
        if not Path(images_dir).is_dir():
            return f"图片文件夹不存在：{images_dir}"
        if not Path(labels_dir).is_dir():
            return f"标签文件夹不存在：{labels_dir}"
        out = Path(output_dir)
        if out.exists() and not out.is_dir():
            return f"输出路径已存在但不是文件夹：{output_dir}"
        if out.exists() and count_entries(out) > 0:
            return (
                f"输出文件夹不是空的：{output_dir}\n"
                "请选择一个空文件夹，或先清空其中的内容。"
            )
        if out.exists():
            try:
                if out.resolve() == Path(labels_dir).resolve():
                    return "输出文件夹不能与标签文件夹相同。"
            except OSError:
                pass
        if _is_inside(out, labels_dir):
            return (
                f"输出文件夹不能位于标签文件夹内部：{output_dir}\n"
                "否则下次筛选会把刚移动出的标签也当成源标签。"
            )
        return None

    def _start(self):
        images_dir = self.images_edit.text().strip()
        labels_dir = self.labels_edit.text().strip()
        output_dir = self.output_edit.text().strip()
        if not images_dir or not labels_dir or not output_dir:
            QtWidgets.QMessageBox.warning(
                self, "提示", "请填写图片文件夹、标签文件夹和输出文件夹。"
            )
            return

        error = self._validate(images_dir, labels_dir, output_dir)
        if error:
            QtWidgets.QMessageBox.warning(self, "提示", error)
            return

        self._persist_config()
        self.log_view.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = LabelFilterWorker(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=output_dir,
            recursive=self.recursive_check.isChecked(),
            keep_structure=self.structure_check.isChecked(),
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

    def _on_finished(self, moved, missing, failed):
        self.start_btn.setEnabled(True)
        worker = self._worker
        if worker is not None and worker.error_message:
            QtWidgets.QMessageBox.warning(
                self, "异常终止",
                f"筛选过程异常终止：{worker.error_message}\n\n"
                f"已完成：移动 {moved} 个，缺标签 {missing} 张，失败 {failed} 个。",
            )
            return
        QtWidgets.QMessageBox.information(
            self, "完成",
            f"筛选完成：移动 {moved} 个标签，缺标签 {missing} 张，失败 {failed} 个。",
        )
