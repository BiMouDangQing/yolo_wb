"""图片工具前端主程序。

通过 import 引入功能模块并挂载到侧栏导航。新增功能只需：
1. 在 modules/ 下新建模块（继承 QWidget，提供 MODULE_TITLE 类属性）；
2. 在下方 MODULES 列表里 import 并加入即可（顺序即标签页顺序）；
3. 可选：在 NAV_GROUPS 里把该模块标题归入某个侧栏分组，
   未登记的模块会自动落到末尾「其他」分组。
"""

import sys
from pathlib import Path
from string import Template

# 把项目根目录加入 sys.path，使 modules 内部对 config / log 包的 import 生效
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from qt_binding import QtCore, QtGui, QtWidgets
from config import load as load_config, save_state as save_config_state
from modules.analysis import AnalysisModule
from modules.assemble import AssembleModule
from modules.augment import AugmentModule
from modules.background import BackgroundModule
from modules.converter import ConverterModule
from modules.dedup import DedupModule
from modules.extract import ExtractModule
from modules.label_check import LabelCheckModule
from modules.label_convert import LabelConvertModule
from modules.label_delete import LabelDeleteModule
from modules.label_filter import LabelFilterModule
from modules.label_merge import LabelMergeModule
from modules.label_pick import LabelPickModule
from modules.label_remap import LabelRemapModule
from modules.label_rename import LabelRenameModule
from modules.label_unify import LabelUnifyModule
from modules.miss_label import MissLabelModule
from modules.merge_labels import MergeLabelsModule
from modules.overexposure import OverexposureModule
from modules.quality import QualityModule
from modules.predict_labels import PredictLabelsModule
from modules.predict_filter import PredictFilterModule
from modules.predict_map import PredictMapModule
from modules.rename import RenameModule
from modules.resize import ResizeModule
from modules.split import SplitModule
from modules.underexposure import UnderexposureModule
from modules.visualize import VisualizeModule
from modules.video_extract import VideoExtractModule
from modules.video_process import VideoProcessModule
from modules.white_balance import WhiteBalanceModule

# 项目根目录下的 logo 图片
LOGO_PATHS = [
    Path(__file__).resolve().parent.parent / "lg.png",
]

# 设计 token：低彩度暖中性底，绿色只作信号色（主操作 / 当前页 / 进度）。
# QSS 里用 $name 引用，避免同一色值散落各处。
BG = "#F6F7F3"           # 应用底色
SURFACE = "#FFFFFF"      # 内容区、输入框
SIDEBAR = "#F1F2EC"      # 侧栏底
INK = "#1D211B"          # 主文字（对 BG 16:1）
INK_MUTED = "#5F665C"    # 次文字（对 BG 5.5:1）
INK_FAINT = "#8A9186"    # 分组标题、占位符
BORDER = "#E1E3DB"       # 分隔线与容器描边
BORDER_STRONG = "#C9CEC1"  # 输入框描边
ACCENT = "#2F6B3C"       # 主操作（白字 6.4:1）
ACCENT_DARK = "#24532E"  # 主操作 hover、选中文字
ACCENT_SOFT = "#E9EFE5"  # 选中底

STYLESHEET = Template(
    """
QWidget {
    background: transparent;
    color: $ink;
    font-size: 13px;
    font-family: "Microsoft YaHei", "Segoe UI", "PingFang SC", sans-serif;
}
QWidget#appRoot {
    background: $bg;
}
QDialog, QMessageBox {
    background: $surface;
}
QLabel {
    background: transparent;
    color: $ink;
}
QLabel#appTitle {
    font-size: 17px;
    font-weight: bold;
    color: $ink;
}
QLabel#appSlogan {
    font-size: 12px;
    color: $ink_muted;
}
QLabel#pageHint {
    background: #F4F6F0;
    border: 1px solid $border;
    border-left: 3px solid $accent;
    border-radius: 6px;
    color: $ink_muted;
    padding: 10px 12px;
}
QWidget#appHeader {
    border-bottom: 1px solid $border;
}
QFrame#contentCard {
    background: $surface;
    border: 1px solid $border;
    border-radius: 8px;
}
QScrollArea#sidebar {
    background: $sidebar;
    border: 1px solid $border;
    border-radius: 8px;
}
QScrollArea#sidebar > QWidget > QWidget {
    background: $sidebar;
}
"""
    # 按钮：默认是次要操作，role=primary 才是主操作，role=nav 是侧栏导航
    """
QPushButton {
    background: $surface;
    color: $ink;
    border: 1px solid $border_strong;
    border-radius: 5px;
    padding: 5px 14px;
    min-height: 18px;
}
QPushButton:hover {
    background: #F3F5EF;
    border-color: #B4BBAE;
}
QPushButton:pressed {
    background: #EBEEE5;
}
QPushButton:focus {
    border: 2px solid $accent;
    padding: 4px 13px;
}
QPushButton:disabled {
    background: #F7F8F4;
    border-color: $border;
    color: $ink_faint;
}
QPushButton[role="primary"] {
    background: $accent;
    color: #FFFFFF;
    border: 1px solid $accent;
    font-weight: bold;
}
QPushButton[role="primary"]:hover {
    background: $accent_dark;
    border-color: $accent_dark;
}
QPushButton[role="primary"]:pressed {
    background: #1C4524;
    border-color: #1C4524;
}
QPushButton[role="primary"]:focus {
    border: 2px solid #17381D;
    padding: 4px 13px;
}
QPushButton[role="primary"]:disabled {
    background: #B7C6B6;
    border-color: #B7C6B6;
    color: #F2F6F1;
}
QPushButton[role="nav"] {
    background: transparent;
    border: none;
    border-left: 2px solid transparent;
    border-radius: 0;
    padding: 4px 12px;
    text-align: left;
    color: $ink_muted;
    font-weight: normal;
    min-height: 16px;
}
QPushButton[role="nav"]:hover {
    background: #E7EAE1;
    color: $ink;
}
QPushButton[role="nav"]:focus {
    background: #E7EAE1;
    color: $ink;
}
QPushButton[role="nav"]:checked {
    background: $accent_soft;
    border-left: 2px solid $accent;
    color: $accent_dark;
    font-weight: bold;
}

/* 分组折叠头：小号大写感标题，右侧箭头表示展开 / 收起 */
QPushButton[role="group"] {
    background: transparent;
    border: none;
    border-radius: 0;
    padding: 9px 10px 4px 10px;
    text-align: left;
    color: $ink_faint;
    font-size: 11px;
    font-weight: bold;
    min-height: 14px;
}
QPushButton[role="group"]:hover {
    color: $ink_muted;
}
QPushButton[role="group"]:focus {
    color: $ink_muted;
    border: 1px solid $border_strong;
    padding: 8px 9px 3px 9px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 18px;
    color: $ink;
    selection-background-color: $accent_soft;
    selection-color: $accent_dark;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 2px solid $accent;
    padding: 3px 7px;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: #F7F8F4;
    border-color: $border;
    color: $ink_faint;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 6px;
    padding: 4px;
    outline: none;
    selection-background-color: $accent_soft;
    selection-color: $accent_dark;
}
QPlainTextEdit, QTextEdit {
    background: #FAFBF7;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 6px 8px;
    color: $ink;
    selection-background-color: $accent_soft;
    selection-color: $accent_dark;
}
QPlainTextEdit:focus, QTextEdit:focus {
    border: 1px solid $accent;
}
QTableWidget, QTableView {
    background: $surface;
    border: 1px solid $border;
    border-radius: 6px;
    gridline-color: #EDEFE8;
    alternate-background-color: #FAFBF7;
    selection-background-color: $accent_soft;
    selection-color: $accent_dark;
}
QHeaderView::section {
    background: #F2F4ED;
    color: $ink_muted;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid #E7EAE1;
    border-bottom: 1px solid $border;
    font-weight: bold;
}
QTableCornerButton::section {
    background: #F2F4ED;
    border: none;
}
QCheckBox, QRadioButton {
    background: transparent;
    color: $ink;
    spacing: 7px;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 15px;
    height: 15px;
}
QCheckBox:disabled, QRadioButton:disabled {
    color: $ink_faint;
}
QGroupBox {
    background: #FBFCF8;
    border: 1px solid $border;
    border-radius: 8px;
    margin-top: 12px;
    padding: 14px 12px 10px 12px;
    font-weight: bold;
    color: $ink_muted;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
}
QProgressBar {
    background: #EAEDE4;
    border: none;
    border-radius: 5px;
    min-height: 16px;
    max-height: 16px;
    text-align: center;
    color: $ink;
    font-size: 11px;
}
QProgressBar::chunk {
    background: #4E8F5B;
    border-radius: 5px;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #C7CDC0;
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #AEB6A6;
}
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #C7CDC0;
    border-radius: 3px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover {
    background: #AEB6A6;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0;
    height: 0;
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: transparent;
}
QSplitter::handle {
    background: $border;
}
QToolTip {
    background: $ink;
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 5px 8px;
}
"""
).substitute(
    bg=BG,
    surface=SURFACE,
    sidebar=SIDEBAR,
    ink=INK,
    ink_muted=INK_MUTED,
    ink_faint=INK_FAINT,
    border=BORDER,
    border_strong=BORDER_STRONG,
    accent=ACCENT,
    accent_dark=ACCENT_DARK,
    accent_soft=ACCENT_SOFT,
)


# 功能模块清单（顺序即标签页顺序，新增功能在此加一行即可）
MODULES = [
    ConverterModule,
    LabelConvertModule,
    LabelCheckModule,
    LabelFilterModule,
    MergeLabelsModule,
    MissLabelModule,
    PredictLabelsModule,
    PredictFilterModule,
    PredictMapModule,
    WhiteBalanceModule,
    DedupModule,
    QualityModule,
    OverexposureModule,
    UnderexposureModule,
    AugmentModule,
    AnalysisModule,
    SplitModule,
    BackgroundModule,
    RenameModule,
    AssembleModule,
    LabelUnifyModule,
    LabelRemapModule,
    LabelRenameModule,
    LabelMergeModule,
    LabelDeleteModule,
    LabelPickModule,
    ResizeModule,
    VisualizeModule,
    ExtractModule,
    VideoExtractModule,
    VideoProcessModule,
]


# 侧栏分组（只影响导航显示，不改变 MODULES 的加载顺序）。
# 未在此登记的模块会自动落到末尾「其他」分组。
NAV_GROUPS = [
    ("标注处理", [
        "标注转换",
        "标注合并",
        "标注质检",
        "标签筛选",
        "标签挑选",
        "漏标检测",
        "类别合并",
        "标签统一",
        "标签映射",
        "类别重命名",
        "标签删除",
    ]),
    ("图像处理", [
        "图片转换",
        "图片提取",
        "图片重命名",
        "图片缩放",
        "图片去重",
        "废图筛选",
        "过曝处理",
        "过暗处理",
        "白平衡",
    ]),
    ("视频", [
        "视频处理",
        "视频抽帧",
    ]),
    ("预测", [
        "预测标注",
        "预测筛选",
        "预测映射",
    ]),
    ("数据集构建", [
        "数据集切分",
        "数据集汇总",
        "数据增强",
        "背景添加",
        "数据集分析",
        "标签可视化",
    ]),
]


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("appRoot")
        self.setWindowTitle("果蔬图片工具")
        self.resize(1080, 760)
        self._set_window_icon()

        self.stack = QtWidgets.QStackedWidget()
        self._nav_buttons = {}
        self._module_widgets = {}
        # 分组折叠：标题按钮 -> 条目容器，以及每个条目所属的分组名
        self._group_headers = {}
        self._group_bodies = {}
        self._group_of = {}
        self._collapsed_groups = set()

        for cls in MODULES:
            self.add_module(cls())

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())

        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(16, 16, 16, 16)
        body.setSpacing(16)
        body.addWidget(self._build_sidebar(), 0)

        card = QtWidgets.QFrame()
        card.setObjectName("contentCard")
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(18, 16, 18, 16)

        # 模块最小高度累加起来会顶高窗口，放进滚动区让窗口尺寸保持稳定
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setObjectName("contentScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self.stack)
        card_layout.addWidget(self._scroll)
        body.addWidget(card, 1)
        root.addLayout(body, 1)

        # 侧栏显示顺序与 stack 加载顺序不同，初始页必须显式同步，
        # 否则侧栏选中项和内容区对不上。
        self._show_module(self._restore_page())

    # 记住上次打开页面的配置小节名（与各模块的业务 section 隔离）
    STATE_SECTION = "ui"
    SELECTED_PAGE_KEY = "selected_page"
    COLLAPSED_KEY = "collapsed_groups"

    def _restore_page(self):
        """返回启动时应显示的页面标题：优先上次选择，其次侧栏首项。"""
        saved = load_config(self.STATE_SECTION).get(self.SELECTED_PAGE_KEY)
        if isinstance(saved, str) and saved in self._module_widgets:
            return saved
        ordered = [t for _, titles in self._grouped_nav() for t in titles]
        return ordered[0] if ordered else next(iter(self._module_widgets))

    def _save_page(self):
        title = getattr(self.stack.currentWidget(), "MODULE_TITLE", None)
        if isinstance(title, str) and title:
            save_config_state(self.STATE_SECTION, {self.SELECTED_PAGE_KEY: title})

    def closeEvent(self, event):
        """关闭时记住当前页面。"""
        self._save_page()
        super().closeEvent(event)

    def _set_window_icon(self):
        """设置窗口图标（取第一个存在的 logo）。"""
        for path in LOGO_PATHS:
            if path.is_file():
                self.setWindowIcon(QtGui.QIcon(str(path)))
                return

    def _logo_pixmap(self, height=34):
        """返回第一个可用的 logo 缩略图，没有则返回 None。"""
        for path in LOGO_PATHS:
            if path.is_file():
                pixmap = QtGui.QPixmap(str(path))
                if not pixmap.isNull():
                    return pixmap.scaledToHeight(
                        height, QtCore.Qt.SmoothTransformation
                    )
        return None

    def _build_header(self):
        """顶部：logo + 应用名 + 一行说明。"""
        header = QtWidgets.QWidget()
        header.setObjectName("appHeader")
        row = QtWidgets.QHBoxLayout(header)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(12)

        pixmap = self._logo_pixmap()
        if pixmap is not None:
            label = QtWidgets.QLabel()
            label.setPixmap(pixmap)
            row.addWidget(label)

        text_col = QtWidgets.QVBoxLayout()
        text_col.setSpacing(2)
        title = QtWidgets.QLabel("果蔬图片工具")
        title.setObjectName("appTitle")
        slogan = QtWidgets.QLabel("YOLO 数据集图片与标签的批量处理")
        slogan.setObjectName("appSlogan")
        text_col.addWidget(title)
        text_col.addWidget(slogan)
        row.addLayout(text_col)
        row.addStretch()
        return header

    def _build_sidebar(self):
        """左侧分组导航。22 个模块平铺会挤成两行，分组后一屏可扫完。

        分组标题即折叠开关：收起后只留一行标题，展开还原全部条目。
        折叠状态存进 ui section，与页面记忆一样重启后保留。
        """
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("sidebar")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(168)

        inner = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(inner)
        col.setContentsMargins(0, 6, 0, 10)
        col.setSpacing(0)

        group = QtWidgets.QButtonGroup(self)
        group.setExclusive(True)

        self._collapsed_groups = self._load_collapsed()
        for group_name, titles in self._grouped_nav():
            header = None
            body = None
            if group_name:
                header = QtWidgets.QPushButton()
                header.setProperty("role", "group")
                header.setCursor(QtCore.Qt.PointingHandCursor)
                header.clicked.connect(
                    lambda _=False, n=group_name: self._toggle_group(n)
                )
                header.style().unpolish(header)
                header.style().polish(header)
                self._group_headers[group_name] = header
                col.addWidget(header)

                body = QtWidgets.QWidget()
                body_col = QtWidgets.QVBoxLayout(body)
                body_col.setContentsMargins(0, 0, 0, 0)
                body_col.setSpacing(0)
                self._group_bodies[group_name] = body
                col.addWidget(body)
                target = body_col
            else:
                target = col

            for title in titles:
                btn = QtWidgets.QPushButton(title)
                btn.setProperty("role", "nav")
                btn.setCheckable(True)
                btn.setCursor(QtCore.Qt.PointingHandCursor)
                btn.setToolTip(self._module_hint(title))
                btn.clicked.connect(
                    lambda _=False, t=title: self._show_module(t)
                )
                group.addButton(btn)
                # 属性选择器需要重新 polish 才会生效
                btn.style().unpolish(btn)
                btn.style().polish(btn)
                self._nav_buttons[title] = btn
                self._group_of[title] = group_name
                target.addWidget(btn)

            if group_name:
                self._apply_group_state(group_name)

        col.addStretch()
        scroll.setWidget(inner)
        return scroll

    def _load_collapsed(self):
        """读取已折叠的分组名集合。"""
        raw = load_config(self.STATE_SECTION).get(self.COLLAPSED_KEY)
        if isinstance(raw, list):
            return {x for x in raw if isinstance(x, str)}
        return set()

    def _save_collapsed(self):
        save_config_state(
            self.STATE_SECTION,
            {self.COLLAPSED_KEY: sorted(self._collapsed_groups)},
        )

    def _apply_group_state(self, group_name):
        """按当前折叠集合刷新某分组的箭头文字与条目可见性。"""
        header = self._group_headers.get(group_name)
        body = self._group_bodies.get(group_name)
        if header is None or body is None:
            return
        collapsed = group_name in self._collapsed_groups
        body.setVisible(not collapsed)
        header.setText(f"{'▸' if collapsed else '▾'} {group_name}")
        action = "展开" if collapsed else "收起"
        header.setToolTip(f"{action}「{group_name}」分组")

    def _toggle_group(self, group_name):
        if group_name in self._collapsed_groups:
            self._collapsed_groups.discard(group_name)
        else:
            self._collapsed_groups.add(group_name)
        self._apply_group_state(group_name)
        self._save_collapsed()

    def _module_hint(self, title):
        """取模块 docstring 的首句作为导航提示，避免多行长文本。"""
        doc = (self._module_widgets[title].__class__.__doc__ or "").strip()
        first = doc.splitlines()[0].strip() if doc else ""
        return first or title

    def _grouped_nav(self):
        """按 NAV_GROUPS 归组；未登记的模块落到末尾「其他」。"""
        seen = set()
        result = []
        for group_name, titles in NAV_GROUPS:
            known = [t for t in titles if t in self._module_widgets]
            seen.update(known)
            if known:
                result.append((group_name, known))
        rest = [t for t in self._module_widgets if t not in seen]
        if rest:
            result.append(("其他", rest))
        return result

    def _show_module(self, title):
        widget = self._module_widgets[title]
        self.stack.setCurrentWidget(widget)
        btn = self._nav_buttons.get(title)
        if btn is not None:
            btn.setChecked(True)
        # 当前页不能藏在收起的组里，否则用户看不到自己在哪
        group_name = self._group_of.get(title)
        if group_name and group_name in self._collapsed_groups:
            self._collapsed_groups.discard(group_name)
            self._apply_group_state(group_name)
            self._save_collapsed()
        # 切换即记录，异常退出也能记住上次页面
        self._save_page()

    def add_module(self, widget):
        """把一个功能模块（QWidget）挂载为一个页面。"""
        title = getattr(widget, "MODULE_TITLE", widget.__class__.__name__)
        self._mark_primary_action(widget)
        self._module_widgets[title] = widget
        self.stack.addWidget(widget)

    @staticmethod
    def _mark_primary_action(widget):
        """把模块的主操作按钮标记为 role=primary。

        各功能模块统一用 self.start_btn 作为「开始处理」入口（22/22 遵循），
        其余按钮（浏览 / 恢复 / 上一张）保持次要样式，避免整屏一片实心绿。
        """
        btn = getattr(widget, "start_btn", None)
        if isinstance(btn, QtWidgets.QPushButton):
            btn.setProperty("role", "primary")
            btn.setMinimumHeight(36)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            btn.style().unpolish(btn)
            btn.style().polish(btn)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

