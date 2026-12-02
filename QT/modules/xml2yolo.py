"""XML 标注转 YOLO 模块：把 Pascal VOC / LabelImg 的 XML 标注转成 YOLO txt，并筛选无标注图片。

复用 tools/xml2yolo.py 中的解析与转换函数，后台 QThread 执行，避免阻塞界面。
"""

import importlib.util
import shutil
from pathlib import Path

import cv2
import numpy as np

from config import load as load_config, save as save_config
from logs import write_log
from modules._history import HistoryBar
from qt_binding import QtCore, QtGui, QtWidgets, Signal

from modules._preview import PreviewBrowser, make_thumb_bgr

# 项目根/tools：QT/modules/xml2yolo.py -> parents[2] 即项目根目录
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
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def draw_boxes(img_bgr, boxes):
    """在 BGR 图上画出标注框，用于验证转换。"""
    out = img_bgr.copy()
    for name, xmin, ymin, xmax, ymax in boxes:
        cv2.rectangle(out, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
    return out


def draw_segments(img_bgr, segments):
    """在 BGR 图上画出分割多边形，用于验证转换。

    segments 为 [(name, points), ...]，points 为像素坐标 [x1,y1,x2,y2,...]。
    """
    out = img_bgr.copy()
    for name, points in segments:
        pts = []
        for i in range(0, len(points), 2):
            pts.append((int(points[i]), int(points[i + 1])))
        if len(pts) >= 3:
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [arr], True, (0, 255, 0), 2)
    return out


class Xml2YoloWorker(QtCore.QThread):
    """后台执行 XML 转 YOLO 与无标注筛选。"""

    log = Signal(str)
    progress = Signal(int, int)  # (当前进度, 总数)
    previews = Signal(object, object)  # (缩略图列表, 文件名列表)
    finished = Signal(int, int, int, int)  # (转换数, 失败数, 无标注数, 验证异常数)

    def __init__(self, images_dir, xml_dir, labels_dir, unlabeled_dir,
                 classes, move_unlabeled, no_unlabeled, format="xml",
                 out_format="detect", edit_user="", parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.xml_dir = xml_dir
        self.labels_dir = labels_dir
        self.unlabeled_dir = unlabeled_dir
        self.classes = classes
        self.move_unlabeled = move_unlabeled
        self.no_unlabeled = no_unlabeled
        self.format = format
        self.out_format = out_format  # detect / seg
        self.edit_user = edit_user  # labelImg 输出的 lastEditUser 标注人

    def run(self):
        if self.format == "isat2labelimg":
            self._run_labelimg()
            return

        if self.format == "isat":
            mod = _load_tools_module("isat2yolo")
            ext = ".JSON"
            fmt_name = "ISAT JSON"
            parse_fn = mod.parse_isat
        else:
            mod = _load_tools_module("xml2yolo")
            ext = ".XML"
            fmt_name = "XML"
            parse_fn = mod.parse_xml

        is_seg = self.out_format == "seg"
        if is_seg:
            parse_fn = getattr(mod, "parse_isat_seg", None) or getattr(mod, "parse_xml_seg", None)
        supported = mod.SUPPORTED_EXTS
        read_image_size = mod.read_image_size
        to_yolo_line = mod.to_yolo_seg_line if is_seg else mod.to_yolo_line
        resolve_classes = mod.resolve_classes
        verify_roundtrip = mod.verify_roundtrip
        repair_lines = mod.repair_lines

        images_dir = Path(self.images_dir).expanduser()
        if not images_dir.is_dir():
            self.log.emit(f"图片目录不存在：{images_dir}")
            self.finished.emit(0, 0, 0, 0)
            return

        xml_dir = Path(self.xml_dir).expanduser() if self.xml_dir else images_dir
        if not xml_dir.is_dir():
            self.log.emit(f"{fmt_name} 目录不存在：{xml_dir}")
            self.finished.emit(0, 0, 0, 0)
            return

        # 收集图片
        images = {
            p.stem: p
            for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.upper() in supported
        }
        if not images:
            self.log.emit("图片目录中没有找到图片。")
            self.finished.emit(0, 0, 0, 0)
            return

        # 收集并解析标注文件
        xml_files = sorted(
            p for p in xml_dir.rglob("*")
            if p.is_file() and p.suffix.upper() == ext
        )
        if not xml_files:
            self.log.emit(f"没有找到 {fmt_name} 标注文件。")
            self.finished.emit(0, 0, 0, 0)
            return

        records = []
        failed_stems = set()  # 解析失败的标注文件 stem，避免被误判为「无标注」
        for xml_path in xml_files:
            try:
                records.append((xml_path, *parse_fn(xml_path)))
            except Exception as exc:  # noqa: BLE001
                self.log.emit(f"[跳过] {fmt_name} 解析失败 {xml_path}：{exc}")
                failed_stems.add(xml_path.stem)

        class_map = resolve_classes(records, self.classes)

        labels_dir = Path(self.labels_dir).expanduser() if self.labels_dir else None
        if labels_dir:
            labels_dir.mkdir(parents=True, exist_ok=True)

        ok = fail = 0
        verify_ok = verify_bad = 0
        repaired_count = 0
        thumbs = []
        thumb_labels = []
        annotated_stems = set(failed_stems)  # 解析失败的文件不参与无标注筛选
        verify_failed_dir = (labels_dir if labels_dir else xml_dir) / "verify_failed"
        for i, (xml_path, filename, width, height, boxes) in enumerate(records, 1):
            self.progress.emit(i, len(records))

            # XML 缺少 size 时从图片回退读取尺寸
            if not width or not height:
                img_path = images.get(xml_path.stem)
                if img_path:
                    try:
                        width, height = read_image_size(img_path)
                    except Exception as exc:  # noqa: BLE001
                        self.log.emit(f"[失败] 无法读取图片尺寸 {img_path}：{exc}")

            if not width or not height:
                fail += 1
                self.log.emit(f"[失败] 缺少尺寸信息：{xml_path}")
                continue

            lines = []
            for item in boxes:
                if is_seg:
                    name, points = item
                    line = to_yolo_line(name, points, width, height, class_map)
                else:
                    name, xmin, ymin, xmax, ymax = item
                    line = to_yolo_line(name, xmin, ymin, xmax, ymax, width, height, class_map)
                if line is not None:
                    lines.append(line)
                else:
                    self.log.emit(f"[警告] 未知类别 '{name}'（{xml_path.name}），已忽略")

            if not lines:
                # 0 个有效框 → 视为无标注（与分析口径一致）
                self.log.emit(f"[无标注] {xml_path.name}（0 个有效框）")
                continue

            ok += 1
            annotated_stems.add(xml_path.stem)
            if filename:
                annotated_stems.add(Path(filename).stem)

            # 验证：反算 YOLO 行与原始标注对比，量化偏差
            verify_roundtrip = mod.verify_roundtrip
            img_size = None
            img_path = images.get(xml_path.stem)
            if img_path:
                try:
                    img_size = read_image_size(img_path)
                except Exception:
                    img_size = None
            matched, total, max_err, details = verify_roundtrip(
                lines, boxes, width, height, is_seg, img_size=img_size)
            if details:
                # 尝试用图片显示尺寸重新归一化，自动修复「尺寸不匹配」导致的偏移
                repaired = repair_lines(lines, boxes, width, height, img_size, is_seg, class_map)
                if repaired is not None:
                    lines, matched, total, max_err = repaired
                    repaired_count += 1
                    dst = (labels_dir / (xml_path.stem + ".txt")) if labels_dir else xml_path.with_suffix(".txt")
                    self.log.emit(f"[已修复] {xml_path.name}: 按图片显示尺寸 {int(img_size[0])}x{int(img_size[1])} 重新归一化，"
                                  f"重新验证 {matched}/{total} 框通过（最大偏差 {max_err:.2f}px）")
                else:
                    verify_bad += 1
                    self.log.emit(f"[验证异常] {xml_path.name}: {'; '.join(details)}")
                    # 异常标签隔离到 verify_failed/ 目录，避免混入正常 labels
                    verify_failed_dir.mkdir(parents=True, exist_ok=True)
                    dst = verify_failed_dir / (xml_path.stem + ".txt")
                    self.log.emit(f"          已隔离到: {dst}（不写入正常 labels）")
            else:
                verify_ok += 1
                dst = (labels_dir / (xml_path.stem + ".txt")) if labels_dir else xml_path.with_suffix(".txt")
                self.log.emit(f"[成功] {xml_path.name} -> {dst.name}（{len(lines)} 个框）")
                self.log.emit(f"[验证通过] {xml_path.name}: {matched}/{total} 框坐标一致（最大偏差 {max_err:.2f}px）")
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

            img_path = images.get(xml_path.stem)
            if img_path:
                try:
                    img = imread_unicode(img_path)
                    if img is not None:
                        annotated = draw_segments(img, boxes) if is_seg else draw_boxes(img, boxes)
                        thumbs.append(make_thumb_bgr(annotated))
                        thumb_labels.append(f"{xml_path.name}（{len(lines)} 个框）")
                except Exception as exc:  # noqa: BLE001
                    self.log.emit(f"缩略图生成失败：{img_path}（{exc}）")

        # 保存 classes.txt
        classes_out = (labels_dir if labels_dir else xml_dir) / "classes.txt"
        classes_out.write_text(
            "\n".join(name for name, _ in sorted(class_map.items(), key=lambda kv: kv[1])) + "\n",
            encoding="utf-8",
        )
        self.log.emit(f"类别映射（共 {len(class_map)} 类）：{class_map}")
        self.log.emit(f"已保存：{classes_out}")

        # 筛选无标注图片
        unlabeled_count = 0
        if not self.no_unlabeled:
            unlabeled = sorted(
                (img for stem, img in images.items() if stem not in annotated_stems),
                key=lambda p: str(p),
            )
            if unlabeled:
                unlabeled_dir = (
                    Path(self.unlabeled_dir).expanduser()
                    if self.unlabeled_dir else images_dir.parent / "unlabeled"
                )
                unlabeled_dir.mkdir(parents=True, exist_ok=True)
                moved = 0
                for img in unlabeled:
                    dst = unlabeled_dir / img.name
                    if dst.exists():
                        self.log.emit(f"[跳过] 目标已存在：{dst}")
                        continue
                    if self.move_unlabeled:
                        shutil.move(str(img), str(dst))
                    else:
                        shutil.copy2(img, dst)
                    moved += 1
                unlabeled_count = moved
                action = "移动" if self.move_unlabeled else "复制"
                self.log.emit(f"无标注图片 {len(unlabeled)} 张，已{action} {moved} 张到：{unlabeled_dir}")
            else:
                self.log.emit("所有图片都有标注。")

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)

        self.log.emit(f"\n完成：转换 {ok} 张标注，失败 {fail} 张。")
        self.log.emit(f"验证：通过 {verify_ok} 个，自动修复 {repaired_count} 个，异常 {verify_bad} 个。")
        if verify_bad:
            self.log.emit(f"异常标签已隔离到: {verify_failed_dir}（未写入正常 labels）。")
        self.finished.emit(ok, fail, unlabeled_count, verify_bad)

    def _run_labelimg(self):
        """ISAT JSON → labelImg JSON：复用 tools/isat2labelimg.py，附带转换后校验。"""
        mod = _load_tools_module("isat2labelimg")

        images_dir = Path(self.images_dir).expanduser()
        if not images_dir.is_dir():
            self.log.emit(f"图片目录不存在：{images_dir}")
            self.finished.emit(0, 0, 0, 0)
            return

        json_dir = Path(self.xml_dir).expanduser() if self.xml_dir else images_dir
        if not json_dir.is_dir():
            self.log.emit(f"标注 JSON 目录不存在：{json_dir}")
            self.finished.emit(0, 0, 0, 0)
            return

        out_dir = Path(self.labels_dir).expanduser() if self.labels_dir else None

        def on_preview(img_path, shapes):
            try:
                img = imread_unicode(img_path)
                if img is None:
                    return
                overlay = draw_segments(img, [(s["label"], [c for pt in s["points"] for c in pt])
                                              for s in shapes])
                thumbs.append(make_thumb_bgr(overlay))
                thumb_labels.append(f"{img_path.name}（{len(shapes)} 个标注）")
            except Exception as exc:  # noqa: BLE001
                self.log.emit(f"缩略图生成失败：{img_path}（{exc}）")

        thumbs = []
        thumb_labels = []
        try:
            stats = mod.convert(
                json_dir=json_dir,
                images_dir=images_dir,
                out_dir=out_dir,
                classes=self.classes,
                overwrite=True,
                log=self.log.emit,
                progress=self.progress.emit,
                preview=on_preview,
                edit_user=self.edit_user or None,
            )
        except Exception as exc:  # noqa: BLE001
            self.log.emit(f"[失败] 转换异常：{exc}")
            self.finished.emit(0, 0, 0, 0)
            return

        if thumbs:
            self.previews.emit(thumbs, thumb_labels)
        self.finished.emit(stats["ok"], stats["fail"], stats["skipped"], stats["verify_bad"])


class Xml2YoloModule(QtWidgets.QWidget):
    MODULE_TITLE = "标注转换"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        self._restore_config()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "把 Pascal VOC / LabelImg 的 XML 标注，或 ISAT 的 JSON 标注转成 YOLO txt，\n"
            "并筛选出没有标注的图片到单独文件夹。\n"
            "标注格式选「ISAT JSON → labelImg JSON」时，改为输出 labelImg（X-AnyLabeling）JSON 标注。"
        )
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # 标注格式
        fmt_row = QtWidgets.QHBoxLayout()
        fmt_row.addWidget(QtWidgets.QLabel("标注格式:"))
        self.format_combo = QtWidgets.QComboBox()
        self.format_combo.addItem("Pascal VOC (XML)", "xml")
        self.format_combo.addItem("ISAT (JSON)", "isat")
        self.format_combo.addItem("ISAT JSON → labelImg JSON", "isat2labelimg")
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self.format_combo)
        fmt_row.addSpacing(16)
        fmt_row.addWidget(QtWidgets.QLabel("输出格式:"))
        self.out_format_combo = QtWidgets.QComboBox()
        self.out_format_combo.addItem("YOLO 检测（框）", "detect")
        self.out_format_combo.addItem("YOLO 分割（多边形）", "seg")
        self.out_format_combo.setToolTip(
            "检测：class cx cy w h；分割：class x1 y1 x2 y2 ...\n"
            "ISAT 有真实多边形，XML 只有矩形框（转分割时会输出矩形多边形）。"
        )
        fmt_row.addWidget(self.out_format_combo)
        fmt_row.addStretch()
        layout.addLayout(fmt_row)

        # images 目录
        img_row = QtWidgets.QHBoxLayout()
        img_row.addWidget(QtWidgets.QLabel("images 目录:"))
        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("图片文件夹（必填）")
        img_row.addWidget(self.images_edit, 1)
        img_btn = QtWidgets.QPushButton("浏览")
        img_btn.clicked.connect(self._pick_images)
        img_row.addWidget(img_btn)
        layout.addLayout(img_row)

        # 标注目录（XML 或 ISAT JSON）
        xml_row = QtWidgets.QHBoxLayout()
        self.xml_label = QtWidgets.QLabel("xml 目录:")
        xml_row.addWidget(self.xml_label)
        self.xml_edit = QtWidgets.QLineEdit()
        self.xml_edit.setPlaceholderText("留空表示与图片同目录")
        xml_row.addWidget(self.xml_edit, 1)
        xml_btn = QtWidgets.QPushButton("浏览")
        xml_btn.clicked.connect(self._pick_xml)
        xml_row.addWidget(xml_btn)
        layout.addLayout(xml_row)

        # labels 目录
        lbl_row = QtWidgets.QHBoxLayout()
        self.labels_label = QtWidgets.QLabel("labels 目录:")
        lbl_row.addWidget(self.labels_label)
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("留空表示写到 xml 旁边")
        lbl_row.addWidget(self.labels_edit, 1)
        lbl_btn = QtWidgets.QPushButton("浏览")
        lbl_btn.clicked.connect(self._pick_labels)
        lbl_row.addWidget(lbl_btn)
        layout.addLayout(lbl_row)

        # 无标注筛选
        unl_row = QtWidgets.QHBoxLayout()
        unl_row.addWidget(QtWidgets.QLabel("无标注输出:"))
        self.unlabeled_edit = QtWidgets.QLineEdit()
        self.unlabeled_edit.setPlaceholderText("留空表示 images 同级下的 unlabeled")
        unl_row.addWidget(self.unlabeled_edit, 1)
        unl_btn = QtWidgets.QPushButton("浏览")
        unl_btn.clicked.connect(self._pick_unlabeled)
        unl_row.addWidget(unl_btn)
        layout.addLayout(unl_row)

        opt_row = QtWidgets.QHBoxLayout()
        self.no_unl_check = QtWidgets.QCheckBox("跳过无标注筛选")
        opt_row.addWidget(self.no_unl_check)
        opt_row.addSpacing(12)
        opt_row.addWidget(QtWidgets.QLabel("处理方式:"))
        self.move_combo = QtWidgets.QComboBox()
        self.move_combo.addItem("复制", False)
        self.move_combo.addItem("移动", True)
        opt_row.addWidget(self.move_combo)
        opt_row.addStretch()
        layout.addLayout(opt_row)

        # 类别
        cls_row = QtWidgets.QHBoxLayout()
        cls_row.addWidget(QtWidgets.QLabel("类别 classes:"))
        self.classes_edit = QtWidgets.QLineEdit()
        self.classes_edit.setPlaceholderText("留空自动收集；或填 \"durian,background\"，或 classes.txt 路径")
        cls_row.addWidget(self.classes_edit, 1)
        layout.addLayout(cls_row)

        # 标注人（仅 labelImg 输出模式使用，写入 lastEditUser）
        user_row = QtWidgets.QHBoxLayout()
        self.user_label = QtWidgets.QLabel("标注人 lastEditUser:")
        user_row.addWidget(self.user_label)
        self.user_edit = QtWidgets.QLineEdit()
        self.user_edit.setPlaceholderText("留空表示写入空串（可之后在标注工具里修改）")
        user_row.addWidget(self.user_edit, 1)
        layout.addLayout(user_row)
        self.user_row = user_row

        # 翻页预览（带框标注）
        self.browser = PreviewBrowser(dual=False)
        layout.addWidget(self.browser)

        # 历史配置恢复
        self.history_bar = HistoryBar("xml2yolo", self._apply_config)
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

    def _on_format_changed(self):
        mode = self.format_combo.currentData()
        is_isat = mode in ("isat", "isat2labelimg")
        is_labelimg = mode == "isat2labelimg"
        if is_isat:
            self.xml_label.setText("ISAT JSON 目录:")
            self.xml_edit.setPlaceholderText("ISAT JSON 标注目录（留空表示与图片同目录）")
        else:
            self.xml_label.setText("xml 目录:")
            self.xml_edit.setPlaceholderText("留空表示与图片同目录")

        # labelImg 输出模式下「输出格式 / 无标注筛选」不适用
        self.out_format_combo.setEnabled(not is_labelimg)
        self.unlabeled_edit.setEnabled(not is_labelimg)
        self.no_unl_check.setEnabled(not is_labelimg)
        self.move_combo.setEnabled(not is_labelimg)
        # 标注人仅 labelImg 输出模式有意义
        self.user_edit.setEnabled(is_labelimg)
        self.user_label.setEnabled(is_labelimg)
        self.labels_edit.setPlaceholderText(
            "labelImg JSON 输出目录（留空表示写到输入 JSON 旁边）" if is_labelimg
            else "留空表示写到 xml 旁边"
        )
        if is_labelimg:
            self.no_unl_check.setChecked(True)
            self.labels_label.setText("输出目录:")
        else:
            self.labels_label.setText("labels 目录:")

    def _pick_images(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 images 目录")
        if path:
            self.images_edit.setText(path)

    def _pick_xml(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 xml 目录")
        if path:
            self.xml_edit.setText(path)

    def _pick_labels(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 labels 目录")
        if path:
            self.labels_edit.setText(path)

    def _pick_unlabeled(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择无标注图片输出目录")
        if path:
            self.unlabeled_edit.setText(path)

    def _restore_config(self):
        """恢复上次保存的路径与参数。"""
        self._apply_config(load_config("xml2yolo"))

    def _apply_config(self, cfg):
        fmt = cfg.get("format", "xml")
        fidx = self.format_combo.findData(fmt)
        if fidx >= 0:
            self.format_combo.setCurrentIndex(fidx)
        self._on_format_changed()
        out_fmt = cfg.get("out_format", "detect")
        oidx = self.out_format_combo.findData(out_fmt)
        if oidx >= 0:
            self.out_format_combo.setCurrentIndex(oidx)
        self.images_edit.setText(cfg.get("images_dir", ""))
        self.xml_edit.setText(cfg.get("xml_dir", ""))
        self.labels_edit.setText(cfg.get("labels_dir", ""))
        self.unlabeled_edit.setText(cfg.get("unlabeled_dir", ""))
        self.classes_edit.setText(cfg.get("classes", ""))
        self.user_edit.setText(cfg.get("edit_user", ""))
        self.no_unl_check.setChecked(bool(cfg.get("no_unlabeled", False)))
        move = cfg.get("move", False)
        idx = self.move_combo.findData(move)
        if idx >= 0:
            self.move_combo.setCurrentIndex(idx)

    def _persist_config(self):
        """保存当前路径与参数。"""
        save_config("xml2yolo", {
            "images_dir": self.images_edit.text().strip(),
            "xml_dir": self.xml_edit.text().strip(),
            "labels_dir": self.labels_edit.text().strip(),
            "unlabeled_dir": self.unlabeled_edit.text().strip(),
            "classes": self.classes_edit.text().strip(),
            "edit_user": self.user_edit.text().strip(),
            "move": self.move_combo.currentData(),
            "no_unlabeled": self.no_unl_check.isChecked(),
            "format": self.format_combo.currentData(),
            "out_format": self.out_format_combo.currentData(),
        })

    def _start(self):
        images_dir = self.images_edit.text().strip()
        if not images_dir:
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 images 目录。")
            return

        mode = self.format_combo.currentData()
        if mode == "isat2labelimg" and not (self.xml_edit.text().strip() or images_dir):
            QtWidgets.QMessageBox.warning(self, "提示", "请选择 ISAT JSON 标注目录。")
            return

        self._persist_config()
        self.log_view.clear()
        self.log_view.appendPlainText("开始转换...")
        self.browser.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(0)
        self.start_btn.setEnabled(False)

        self._worker = Xml2YoloWorker(
            images_dir=images_dir,
            xml_dir=self.xml_edit.text().strip(),
            out_format=self.out_format_combo.currentData(),
            format=self.format_combo.currentData(),
            labels_dir=self.labels_edit.text().strip(),
            unlabeled_dir=self.unlabeled_edit.text().strip(),
            classes=self.classes_edit.text().strip(),
            move_unlabeled=self.move_combo.currentData(),
            no_unlabeled=self.no_unl_check.isChecked(),
            edit_user=self.user_edit.text().strip(),
        )
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.previews.connect(self._on_previews)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def _append_log(self, text):
        self.log_view.appendPlainText(text)
        write_log(self.MODULE_TITLE, text)

    def _on_previews(self, items, labels):
        self.browser.set_data(items, labels)

    def _on_finished(self, ok, fail, unlabeled, verify_bad):
        self.start_btn.setEnabled(True)
        if self.format_combo.currentData() == "isat2labelimg":
            msg = f"转换完成：成功 {ok} 个，失败 {fail} 个，跳过 {unlabeled} 个。"
            if verify_bad:
                msg += (f"\n\n⚠ 有 {verify_bad} 个标注验证异常，已隔离到 verify_failed/ 目录"
                        f"（未写入正常输出）。请检查尺寸与坐标后重新转换。")
                QtWidgets.QMessageBox.warning(self, "完成（含验证异常）", msg)
            else:
                QtWidgets.QMessageBox.information(self, "完成", msg)
            return

        msg = f"转换完成：成功 {ok} 张，失败 {fail} 张。"
        if not self.no_unl_check.isChecked():
            msg += f"\n筛选出无标注图片 {unlabeled} 张。"
        if verify_bad:
            msg += f"\n\n⚠ 有 {verify_bad} 个标注验证异常，已隔离到 verify_failed/ 目录（未写入正常 labels）。请检查后重新转换。"
            QtWidgets.QMessageBox.warning(self, "完成（含验证异常）", msg)
        else:
            QtWidgets.QMessageBox.information(self, "完成", msg)
