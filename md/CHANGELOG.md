# 改动日志（CHANGELOG）

按时间倒序记录每次改动。格式：日期 + 模块 + 改动内容。

---

## 2026-12-31

### 新增：预测标注「目标类别」过滤（`tools/predict_labels.py`、`QT/modules/predict_labels.py`）

- **目的**：预测标注时只预测/输出指定的某一个类别，其余类别框/多边形全部丢弃；留空保持全部类别不变。
- **核心逻辑**（`tools/predict_labels.py`）：
  - 配置区新增 `TARGET_CLASS = ""`（空字符串 = 全部类别）。
  - 新增辅助函数 `_keep_target(items, names, target_class)`：空值不过滤；纯数字字符串按 class id 匹配（`int(target_class)`）；其余按类别名在 `names` 中反查 class id，查不到返回空列表（该图无此类别框）。匹配语义与 `predict_filter.py` 的 `_max_confidence` 保持一致。
  - `convert()` 新增参数 `target_class=""`（位于 `stretch` 之后、日志回调之前），拿到 `boxes` / `polys` 后调用 `_keep_target` 过滤，再写入标签与统计。
  - 日志：非空记「目标类别：xxx」，否则「目标类别：全部类别」。
  - `main()` 新增 argparse 参数 `--class`（`dest="target_class"`，`default=TARGET_CLASS`），传给 `convert`。
- **前端**（`QT/modules/predict_labels.py`）：
  - UI 新增「目标类别:」+ `QLineEdit`（placeholder「类别编号或名称（留空=全部类别）」）。
  - `PredictLabelsWorker.__init__` 新增 `target_class` 参数，`run()` 透传给 `convert`。
  - `_build_previews` 预览绘制时复用 `_keep_target` 按 `target_class` 过滤（分割与检测框分支均处理）。
  - `_apply_config` / `_persist_config` 增补 `target_class` 字段（key `"target_class"`），`_start` 读取并传入。
- **实测验证**：`python -m py_compile tools/predict_labels.py QT/modules/predict_labels.py` 通过；`python tools/predict_labels.py --help` 显示 `--class` 参数。

---

## 2026-12-24

### 修复：数据集切分 / 汇总生成的 data.yaml 类别未映射

- **问题**：`data.yaml` 的 `names` 只取界面手填内容，从不读取源数据的 `classes.txt`；`names` 留空时写出占位 `["class0","class1","class2"]`，导致「数据集划分的 yaml 文件的类别没有映射到」。
- **改动**：`QT/modules/split.py`、`tools/assemble.py` 各新增 `_find_classes_txt` / `_names_from_classes_txt` / `_is_default_names` / `_save_classes_txt` 四个模块级辅助函数，规则一致：
  - `names` 留空，或恰为占位序列（`class0` / `class0,class1,...`）时，视为未指定 → 自动读取 `classes.txt`（在 labels 目录本身、上一级、再上一级查找）；读不到再回退占位名。
  - 用户显式填写非占位类别名时优先级最高，不被覆盖（向后兼容）。
  - `nc = len(names)`；成功读到类别时把 `classes.txt` 同步复制到输出目录 `labels/classes.txt`（已存在则不覆盖），供下游读 `labels/classes.txt` 的模块使用。
  - 读取用 `utf-8-sig`，剔除 Windows 写出的 BOM；日志打印实际采用的类别。
- **实测验证**：真实数据（`C:\data\organ\test\新建文件夹`，`labels_dir=.../yolo`，`names=""`，`nc=3`）跑完整切分 → `data.yaml` 输出 `nc: 3` / `names: ["lunkuo", "guodi", "qibu"]`，并生成 `out/labels/classes.txt`；显式 `names` 用例（`apple,pear` / `a,b,c`）不被覆盖；无 `classes.txt` 时正确回退占位。

---

## 2026-12-23

### 新增：预测模块「直接拉伸」预处理（适配非 letterbox 模型）

- **目的**：适配按「直接 resize 拉伸到 320×320」训练的 RKNN 重导出 ONNX，解决默认 letterbox（等比缩放 + 灰边）导致非方形图检不出目标的问题。
- **改动**：`tools/predict_labels.py` 新增 `predict_stretch()`，临时 monkeypatch `ultralytics.data.augment.LetterBox` 令 `scale_fill=True` 并传 `imgsz=320`，`finally` 恢复原 `__init__`；`convert()` / `filter_images()` / `map_images()` 三个核心各加 `--stretch` 开关。
- **前端**：`QT/modules/predict_{labels,filter,map}.py` 三个模块各加「直接拉伸到 320×320」复选框，worker 透传 + 配置持久化。
- **实测验证**：用极端非方形图 `lg.png`（51×183）对比——默认 letterbox 出 0 框，勾选 stretch 后出 10 框（conf 0.854~0.974）；`LetterBox.__init__` 在 stretch 后正确恢复，无污染。

### 新增：RKNN ONNX 转标准格式脚本（`tools/rknn_to_onnx.py`）

- **目的**：解决 RKNN 导出的非标准 YOLO11 检测 ONNX 无法被 ultralytics 直接加载的问题（9 个输出 vs 标准单输出）。
- **逆向结论**：源模型输出为 3 尺度 × 每尺度 3 输出（box `[1,64,sc,sc]` 未解码 DFL 分布、cls `[1,3,sc,sc]` 已 sigmoid、conf 冗余可丢弃），stride=[8,16,32]。
- **转换逻辑**：去掉源模型 9 个 output → 追加 DFL softmax 解码 + dist2bbox（xywh×stride）+ 三尺度 concat → 产出标准单输出 `output0 [1,4+nc,2100]`；常量（reg_max=16、nc=3、stride、anchors=2100）从源输出形状自动推断。
- **metadata**：写入 `task=detect`、`names`（占位 class0/1/2，可用 `--names` 覆盖）、`imgsz=[320,320]`、`nc=3`。
- **CLI**：`--input/--output/--names`；脚本内自带 onnxruntime 自验证（形状 + 数值 + 出框）。
- **产物**：`tools/yolo11s-detect_320_standard.onnx`（已验证 ultralytics 加载 + GPU 推理出 10 框，最高 conf=0.979）。

### 环境修复（`yolo_data` conda 环境）

- 安装 `onnxruntime-gpu==1.23.2`（CUDAExecutionProvider 可用）、补齐 `onnx==1.23.2`；numpy 修复至 2.2.6（曾因误装 onnx 中途失败损坏）。

---

## 2026-12-18

### 新增：预测映射（`tools/predict_map.py`、`QT/modules/predict_map.py`、`QT/qt.py`）

- **目的**：新增「预测映射」功能，把模型预测结果（框 + 置信度）绘制到图片上，可选叠加真实标签做对比。
- **核心逻辑**（`tools/predict_map.py`）：`map_images()` 复用 `predict_labels` 的模型加载与框提取、`visualize` 的标签解析与中文字体绘制；预测框绿色（含置信度 2 位小数）、真实标签红色（检测框矩形 / 分割多边形）；输出保留 images 相对路径结构，中文路径安全读写。
- **前端**（`QT/modules/predict_map.py`）：模型/图片/输出/置信度/标签文件夹（可选）五项输入，完成后 `PreviewBrowser(dual=True)` 并排预览「原图 | 绘制结果」。
- **导航**（`QT/qt.py`）：「预测」分组新增「预测映射」。
- **配置**：新增 `predict_map` 节（model_path / images_dir / out_dir / conf / labels_dir）。

---

### 新增：预测筛选区间比较（`QT/modules/predict_filter.py`、`tools/predict_filter.py`）

- **目的**：给「预测筛选」的比较方式从三种（大于 / 小于 / 等于）扩展到五种，新增「区间内」「区间外」两种双阈值匹配。
- **区间内（between）**：`lo < value < hi`；**区间外（outside）**：`value < lo 或 value > hi`。
- **第二阈值**：新增 `conf2`（默认 0.75），前端「第二阈值」QDoubleSpinBox，仅区间比较时启用；边界自动按 `lo=min(conf,conf2)`、`hi=max(conf,conf2)` 归一化，避免阈值填反。
- **CLI**：新增 `--conf2`；`--compare` 可选值扩为 `greater/less/equal/between/outside`。
- **配置**：`predict_filter` 节新增 `conf2` 持久化。

---

### 新增：预测筛选 + 侧栏「预测」分组（`QT/qt.py`、`QT/modules/predict_filter.py`、`tools/predict_filter.py`）

- **目的**：新增「预测筛选」模块，用模型推理按置信度筛选命中图片，并与「预测标注」一起收纳进独立的「预测」侧栏分组。
- **容器收纳**：`NAV_GROUPS` 新增「预测」分组，收纳「预测标注」「预测筛选」两项；「预测标注」从「标注处理」分组移除。
- **预测筛选**：导入模型 → 递归收集图片 → 逐图推理取所有框最大置信度作为代表值 → 按「大于 / 小于 / 等于」与阈值比较 → 命中图片复制或移动到输出目录（同名冲突自动加 `_1`、`_2` 后缀，移动模式下源即目标时跳过）。
- **前端**：`QT/modules/predict_filter.py`，QThread worker，配置持久化（`predict_filter` 节），完成后弹窗汇总并日志输出命中文件名。
- **CLI**：`tools/predict_filter.py`，`--model/-m`、`--images/-i`、`--out/-o`、`--conf/-c`、`--compare`、`--mode`。
- **配置**：新增 `config/history/predict_filter.json`（`{}`）；更新 `md/预测标注.md` 补充预测筛选说明。

---

## 2026-12-09

### 调整：侧栏新增「视频」分组，视频功能从「图像处理」独立出来（`QT/qt.py`）

- **目的**：把视频相关功能单独归为一个侧栏分组，与图片处理分开，导航更清晰。
- **改动**：在 `NAV_GROUPS` 中新增「视频」分组，包含「视频处理」「视频抽帧」两项；
  这两项从「图像处理」分组中移除。
- **范围**：仅调整侧栏分组展示，不改变模块加载顺序与各模块逻辑。

---

## 2026-12-07

### 新增：视频处理——DAV 转 MP4 + 丢帧检测 + 批量（`tools/video_process.py`、`QT/modules/video_process.py`）

- **目的**：把海康威视 `.dav` 录像批量转成常规 MP4，并检测丢帧。
- **CLI `tools/video_process.py`**：`-i` 视频文件或文件夹、`-o` 输出目录，复用核心 `convert_dav()`。
  ```bash
  python tools/video_process.py -i ./video.dav -o ./out
  python tools/video_process.py -i ./videos -o ./out   # 文件夹批量
  ```
- **核心逻辑**：
  - 逐帧读取（先探测真实可读帧数），用 `mp4v`（MPEG-4 Part 2）编码写出 MP4。
    注：当前环境 ffmpeg 后端缺 OpenH264 库，H.264 编码器不可用，`mp4v` 是唯一可用
    且能生成标准可播放 MP4 的编码器。
  - **丢帧检测**：丢帧 = 声明总帧数 − 实际写出帧数，报告丢帧数与丢帧率；截断视频
    （声明帧数远大于真实可读内容）会正确报出丢帧比例。
  - 批量：文件夹递归扫描 `.dav` 等视频格式。
- **前端 `QT/modules/video_process.py`**：新「视频处理」页。控件：输入视频（文件/文件夹）、
  输出目录；配置持久化（`video_process` 节）；后台 QThread。
- **验证**：完整 DAV（100 帧）转 MP4 无丢帧、输出 MP4 可读 100 帧；截断 DAV（声明 2480 帧
  实际可读 659 帧）报丢 1821 帧（73.43%）；GUI worker 小目录批量（完整+截断）双输出正确；
  CLI 单文件/文件夹正常；主窗口 29 模块构建通过；`py_compile` 通过。

---

## 2026-12-07

### 修复：视频抽帧遇到「声明帧数远超实际可读内容」的截断视频时大量跳过（`tools/video_extract.py`）

- **问题**：部分海康 DAV 视频声明总帧数（如 2480 帧 / 124s），但文件实际可解码内容
  到中途就断了（如 659 帧 / 33s）。之前抽帧按声明帧数计算抽帧点，超过真实可读末帧的
  抽帧点全部读不到，导致**连续几十条「读取失败」**、大量帧漏抽。
- **改动**：新增 `_probe_readable_frames()`——用二分定位真实可读的最后一帧，用真实可读帧数
  重算有效时长与抽帧范围；超出真实末帧的最后一个抽帧点兜底抽取真实最后一帧，不再连续跳过。
  截断提示加容差：仅当缺失帧数超过「2 帧」或「1%」时才提示「后半段可能损坏」，轻微结尾
  抖动静默处理。
- **验证**：复现文件 `03\...105736.dav`（声明 124s、实际 33s）——从连续 60+ 条失败变为
  **0 失败、抽 23 张**并提示损坏；轻微截断（差 5 帧）静默、抽 9 张；完整视频（39s/1.5s→27 张、
  5s/5s→2 张）无回归；主窗口 28 模块构建通过。

---

## 2026-12-03

### 新增：标签类别删除 + 标签挑选预览（`tools/label_delete.py`、`tools/label_pick.py`、`QT/modules/label_delete.py`、`QT/modules/label_pick.py`）

- **标签类别删除**：删除 YOLO 数据集里指定类别的所有框，并正确重排 class_id（删除类别之后的
  类别 id 前移一位），同步更新 `classes.txt`。支持原地修改或输出到新目录。
  ```bash
  python tools/label_delete.py -i ./labels --cls 1-LightBruise
  python tools/label_delete.py -i ./labels -o ./labels_new --cls 1
  ```
- **标签挑选预览**：筛选出「含有指定类别」的图片，批量预览带框标注。
  ```bash
  python tools/label_pick.py -i ./images -l ./labels --cls 2-Puncture
  ```
- **前端**：新「标签删除」「标签挑选」两个页面，归入「标注处理」分组。类别下拉可填名称或 ID、
  自动读 classes.txt；配置持久化（`label_delete` / `label_pick` 节）；后台 QThread；标签挑选带翻页预览。
- **验证**：构造删除场景（删 1-LightBruise 后 3→2、2→1、classes.txt 同步）正确；
  真实数据（Citrus paradisi）标签挑选命中 611 张、预览 500 张缩略图；主窗口 28 模块构建通过；
  `py_compile` 通过。
- **附带清理**：删除 `qt.py` 里 `label_convert` 的重复 import。

---

## 2026-12-03

### 修复：视频抽帧结尾帧读不到被跳过（`tools/video_extract.py`）

- **问题**：DAV 视频结尾的帧常因边界/越界读不到，导致最后一个抽帧点被跳过、
  漏抽结尾帧（如 39s 视频 1.5s 间隔本应抽 27 张，却只抽 26 张）。
- **改动**：新增 `_read_frame_robust()`——读取目标帧失败时**向前递减重试最多 5 帧**
  （回退到真实可读的最后一帧），仍失败再从头逐帧兜底，而不是直接跳过。
- **验证**：复现用户报错文件（`02\...123501.dav`，39s/780帧/2880x1620/20fps）——
  1.5s 间隔抽满 27 张、零读取失败告警；正常场景（471s/60s→8 张、5s/5s→2 张）无回归。

---

## 2026-12-03

### 修复：标注转换跳过「没有对应图片」的孤立标签（`tools/label_convert.py`）

- **问题**：ISAT / labelImg / VOC 的标注文件自带尺寸信息，转换时即使 images 目录里找不到
  对应图片，也会用标注声明的尺寸直接转换，导致「没有图片的孤立标签」也被转换，不合理。
- **改动**：新增 `_resolve_image()`——当**提供了 images 目录**时严格校验，找不到对应图片的
  标注**跳过并打日志**（`[跳过] 找不到对应图片：xxx`）；**未提供 images 目录**时保持原行为
  （纯格式转换，用标注自带尺寸），向后兼容。
- **适用格式**：`read_isat` / `read_voc` / `read_labelimg` 三个 reader 生效；`read_yolo` 本就
  依赖图片尺寸（无图必跳过），`read_coco` 的 images 字段是权威声明、不校验磁盘图片。
- **验证**：构造孤儿标签场景（3 个标注仅 2 个有图）——提供 images 时只转 2 个、孤儿跳过并告警；
  不提供 images 时 3 个全转；labelimg / voc 源同样生效；真实数据（611 图全配对）无回归；
  主窗口 26 模块构建通过。

---

## 2026-12-02

### 修复：视频抽帧支持海康威视 `.dav` 格式（`tools/video_extract.py`、`QT/modules/video_extract.py`）

- **问题**：用户的录像视频是海康威视 `.dav` 格式，`VIDEO_EXTS` 未包含 `.DAV`，导致
  `find_videos()` 找不到文件、无法抽帧。
- **改动**：`VIDEO_EXTS` 新增 `.DAV`；前端「视频抽帧」文件选择过滤器也加入 `*.dav`。
- **说明**：实测这批 `.dav`（文件头 `DHAV`）OpenCV/FFmpeg 后端可直接解码（内部为标准 H.264
  流），`VideoCapture` 正常读出 1920×1080 / 25fps 的真实帧，无需额外转换。
- **验证**：13 个 DAV 文件全部可打开读帧（mean 76–123、std 47–62，非黑帧）；完整 DAV
  （471s / 11775 帧）60s 间隔抽 8 张、短 DAV（2s / 50 帧）2s 间隔抽 2 张，图片内容有效。

---

## 2026-12-01

### 修复：标注转换 YOLO→COCO 的 COCO 输出路径与类别名映射（`tools/label_convert.py`）

- **问题 1（PermissionError）**：COCO 是单文件输出，但用户把 `--output` 指向一个已存在的
  **目录**（`seg/coco`），`write_coco` 直接把目录当文件写导致 `PermissionError: Permission denied`。
- **修复 1**：`write_coco` 智能判断——输出路径是目录（或无 `.json` 后缀且不存在）时，自动写入
  目录下的 `_annotations.coco.json`；是 `.json` 文件则原样使用。
- **问题 2（类别名丢失）**：YOLO→COCO 时，`read_yolo` 直接把数字 class id 当类别名，导致 COCO
  的 `categories` 是 `['0','1','2']` 而非真实类别名。
- **修复 2**：`read_yolo` 读取同目录 `classes.txt`（或 `classification.txt`）建立「行号即 class_id」
  的类别名映射，把数字转成真实类别名（如 `0:LunKuo` / `1:GuoDi` / `2:QiBu`）；无清单文件时保留数字。
- **附带修复**：`read_yolo` 跳过 `classification.txt` 等非标签辅助文件（此前会误当标签、报
  「找不到图片」噪音告警）。
- **验证**：真实数据 YOLO→COCO 输出 611 图、1089 标注，categories 为真实类别名；目录/文件两种
  COCO 输出路径均正常；isat→yolo（自动读 yaml）、无 classes 的数字保留、coco→yolo 往返全回归通过。

---

## 2026-12-01

### 修复：标注转换支持自动读取 ISAT 的 `isat.yaml` 类别（`tools/label_convert.py`）

- **问题**：ISAT 的类别清单写在 `isat.yaml`（`label: [{color, name}, ...]`），而转换的
  `resolve_classes` 之前只支持 `classes.txt`（纯文本行）或逗号分隔，无法读取 yaml，导致
  ISAT 转 YOLO/COCO 时类别顺序错乱、或把 yaml 当纯文本读成脏行。
- **改动**：
  - `resolve_classes` 新增 `.yaml` / `.yml` 支持：解析 `label[].name`（兼容 `label: [...]`
    字符串列表 / 顶层列表）；解析失败回退纯文本。
  - **自动发现**：ISAT 源且未显式指定 `--classes` 时，自动在源目录（或上级）查找 `isat.yaml`
    / `classes.yaml` 等，作为类别顺序来源，日志给出「自动读取 ISAT 类别：…（N 类）」。
  - **补齐缺失类别**：清单（txt/yaml/逗号）提供优先顺序，但**数据里出现、清单未覆盖的类别
    自动按自然序追加到末尾**，避免「未知类别」被丢弃丢标注。
- **验证**：真实数据（`Citrus paradisi\seg\isat` 611 图，`isat.yaml` 6 类 + 数据中额外 1 个
  `1:GuoDi`）——自动读取 yaml、classes.txt 顺序完全符合 yaml、缺失类别自动追加、零「未知类别」
  告警；显式 `-c isat.yaml`、逗号分隔、`classes.txt`、自动收集四类输入全回归通过；GUI 前端
  自动发现生效（无需改 GUI）。

---

## 2026-12-01

### 新增：标注合并（`tools/merge_labels.py`、`QT/modules/merge_labels.py`）

- **目的**：把多个标注目录（ISAT / labelImg）合并成一个。场景：同一批图片被两次/多人标注，
  文件名一模一样、但标注的类别/目标/范围不一致，需要把同名图的标注全部叠加、类别取并集。
- **CLI `tools/merge_labels.py`**：`-i` 输入目录（可多次指定）、`-o` 输出目录、`-f` 输出格式、
  `--images` 图片目录、`-c` 类别。复用 `label_convert.py` 的 reader/writer 与统一 IR。
  ```bash
  python tools/merge_labels.py -i ./isat -i ./lunkuo/isat -o ./merged --format isat
  python tools/merge_labels.py -i ./isat -i ./label -o ./merged --format labelimg
  ```
- **核心逻辑**：
  - 输入目录自动识别格式（含 `shapes` → labelImg，含 `objects` → ISAT），可混合不同格式合并。
  - 按 `file_name` 的 stem 分组，同图的所有 shapes **按顺序拼接**；目录间不重叠的图原样保留（并集）。
  - 尺寸取首个非空；同名图尺寸不一致时以首个为准并告警。
  - 输出格式任意（isat/labelimg/yolo/voc/coco），类别自动收集（合并后为并集）。
- **前端 `QT/modules/merge_labels.py`**：新「标注合并」页，归入「标注处理」分组。支持动态添加
  多个输入目录行（默认 2 行，可「＋ 添加目录」）、输出目录、输出格式下拉、可选 images 目录、
  类别；带框预览；配置持久化（`merge_labels` 节）；后台 QThread。
- **验证**：真实数据（`Citrus paradisi\seg` 的 `isat` 511 个 + `lunkuo\isat` 612 个，共有 511、
  并集 611）——合并 611 张图、同图 shapes 叠加（1+2=3）、类别并集 7 类全对；混合格式
  （ISAT + labelImg）合并输出 labelImg 正确；GUI worker 端到端通过；主窗口 26 模块构建通过；
  `py_compile` 通过。

---

## 2026-11-30

### 新增：视频抽帧（`tools/video_extract.py`、`QT/modules/video_extract.py`）

- **目的**：输入一个视频（或视频文件夹），按指定间隔（秒）每隔 x 秒抽一帧，输出为图片到指定目录。
- **CLI `tools/video_extract.py`**：`-i` 输入视频文件或文件夹、`-o` 输出目录、`-x` 抽帧间隔（秒）、
  `-f` 输出格式（jpg/png/bmp）、`-p` 文件名前缀。复用核心 `extract_frames()`。
  ```bash
  python tools/video_extract.py -i ./video.mp4 -o ./frames -x 5
  python tools/video_extract.py -i ./videos -o ./frames -x 3 -f png -p img_
  ```
- **核心逻辑**：用 OpenCV（cv2）打开视频，读帧率/帧数/分辨率；按「目标时间点 = i × interval」计算
  帧号 `round(t × fps)`，用 `CAP_PROP_POS_FRAMES` 精确定位抽取，避免逐帧解码的累积误差；
  定位失败时逐帧兜底。支持视频文件夹批量处理。
- **前端 `QT/modules/video_extract.py`**：新「视频抽帧」页，归入「图像处理」分组。控件：输入视频
  （文件/文件夹）、输出目录、抽帧间隔（秒，0.1–3600）、输出格式（JPG/PNG/BMP）、文件名前缀；
  带帧预览；配置持久化（`video_extract` 节）；后台 QThread。
- **验证**：真实视频（300.7s / 57fps / 1920×1080）——CLI 5s 间隔抽 61 张、10s 间隔 31 张、
  60s 间隔 6 张，图片尺寸 1920×1080；GUI worker 15s 间隔 21 张 + 12 张预览；主窗口 25 模块
  构建通过；`py_compile` 通过。

---

## 2026-11-27

### 重构：标注转换统一为五格式任意互转（`tools/label_convert.py`、`QT/modules/label_convert.py`）

- **目的**：把原先分散在 `xml2yolo.py` / `isat2yolo.py` / `isat2labelimg.py` /
  `yolo_coco.py` 里的格式转换，收敛为一个**统一中间表示（IR）**核心，实现
  VOC / ISAT / YOLO / COCO / labelImg 五种格式**任意互转**（面面俱到）。
- **设计**：所有格式先解析为统一 IR（像素坐标 + 类别名称 + detect/seg 区分），
  再由 5 个 writer 输出到目标格式，彻底消除两两转换的重复代码（如多处重复的
  `read_image_size` / `_natural_key` / `to_yolo_line` / 类别解析）。
- **`tools/label_convert.py`**：统一 CLI + `convert(src_fmt, dst_fmt, ...)` 核心，
  含 5 个 reader + 5 个 writer + 通用尺寸/类别工具。
  ```bash
  python tools/label_convert.py -s isat -d yolo -i ./isat -o ./labels --images ./images
  python tools/label_convert.py -s coco -d yolo -i ./annotations.json -o ./labels
  python tools/label_convert.py -s yolo -d coco -i ./labels -o ./ann.json --images ./images
  ```
- **关键处理**：
  - 检测框 vs 分割多边形自动识别；目标格式不支持多边形（如 VOC）时**自动降级为外接矩形**；
    检测框转分割格式时**升级为 4 顶点矩形**。
  - `file_name` 优先用 images 目录里**真实存在**的图片名（兼容 ISAT 的 `info.name` 是过期
    旧文件名的情况，图片已按 json stem 重命名）。
  - 类别语义：COCO `category_id` 连续编号，类别名保留，往返类别语义一致。
  - 尺寸：标注声明优先，缺失回退图片（EXIF 校正）。
- **前端 `QT/modules/label_convert.py`**：新「标注转换」页，源格式/目标格式双下拉（5×5 任意），
  替换旧 `Xml2YoloModule`；`YoloCocoModule`（YOLO↔COCO）功能已并入，故从侧栏移除。
  带框预览、配置持久化（`label_convert` 节）、后台 QThread。
- **验证**：真实 apple 数据集（899 图、5231 框、9 类）跑通 7 个方向
  （isat→yolo/coco/voc/labelimg、coco→yolo、voc→yolo、labelimg→coco），
  **类别语义往返完全一致**（5231 框、9 类全对齐）；GUI worker 双方向端到端 + 预览通过；
  CLI 多方向退出码 0；主窗口 24 模块构建通过；`py_compile` 通过。
- **旧文件保留**：`tools/xml2yolo.py` / `isat2yolo.py` / `isat2labelimg.py` /
  `yolo_coco.py` 及 `QT/modules/xml2yolo.py` / `yolo_coco.py` 未删除（保留独立 CLI 兼容），
  仅前端「标注转换」入口改为统一实现。

---

## 2026-11-27

### 新增：YOLO ↔ COCO 标签格式互转（`tools/yolo_coco.py`、`QT/modules/yolo_coco.py`）

- **目的**：在 YOLO 标签（.txt，检测框 / 分割多边形）与 COCO JSON 之间双向转换。
- **CLI `tools/yolo_coco.py`**：`-m` 方向（`yolo2coco` / `coco2yolo`）、`-i` images、
  `-l` labels、`-c`/`-o` COCO 路径。复用核心 `convert()` 供前端调用。
  ```bash
  python tools/yolo_coco.py -m yolo2coco -i ./images -l ./labels -o ./annotations.json
  python tools/yolo_coco.py -m coco2yolo -c ./annotations.json -o ./labels
  ```
- **核心逻辑**：
  - YOLO → COCO：扫描 images（读真实尺寸）+ labels，逐图解析 txt（按行字段数自动识别
    检测框 4 值 / 分割多边形 ≥6 偶数），合并为一个 COCO JSON；分割写 `segmentation`，
    检测只写 `bbox`；生成 `classes.txt` 派生的类别名。
  - **稀疏 class id 重映射**：YOLO 的 class id 可能是稀疏的（如 0,4,5,7），而 COCO 的
    `category_id` 必须连续。转换时建立「YOLO class_id ↔ COCO category_id」映射，COCO
    侧连续编号（1-based），类别名从 classes.txt 取。往返后 class id 数字可能变紧凑，但
    **类别语义（每个框是什么类）完全保持**。
  - COCO → YOLO：读 JSON，按 `images[].file_name` 逐图写 txt（有 `segmentation` 写多边形，
    否则用 `bbox` 写检测框），并生成 classes.txt。
  - 退出码 0 成功 / 1 有失败 / 2 参数错误。
- **前端 `QT/modules/yolo_coco.py`**：新「YOLO↔COCO」页，归入「标注处理」分组。方向下拉
  （YOLO→COCO / COCO→YOLO），切换时自动调整控件（coco2yolo 禁用 images 目录、标签文案变化）；
  配置持久化（`yolo_coco` 节）；后台 QThread。
- **验证**：真实 YOLO 分割数据（apple 数据集）往返转换——39 个分割标注正确往返、6 张图
  COCO 结构完整（images/annotations/categories）、**所有框类别语义往返一致**、COCO
  category_id 连续；GUI worker 离屏双方向端到端通过；CLI 双方向退出码 0；主窗口 25 模块
  构建通过；`py_compile` 通过。

---

## 2026-11-27

### 新增：模型预测标注（`tools/predict_labels.py`、`QT/modules/predict_labels.py`）

- **目的**：导入一个模型，对图片批量推理自动生成标签，标签格式可选（YOLO 检测框 /
  YOLO 分割多边形 / COCO JSON），并带「分割模型输出检测框」开关。
- **CLI `tools/predict_labels.py`**：`-m` 模型、`-i` 图片目录、`-o` 输出目录、`-f`
  格式（`yolo` / `yolo-seg` / `coco`）、`-c` 置信度、`--seg-as-detect` 开关。
  复用核心 `convert()`，供前端调用。
  ```bash
  python tools/predict_labels.py -m best-seg.pt -i ./images -o ./labels -f yolo-seg
  python tools/predict_labels.py -m best-seg.pt -i ./images -o ./labels -f yolo --seg-as-detect
  python tools/predict_labels.py -m best.pt -i ./images -o ./coco -f coco
  ```
- **核心逻辑**：
  - 自动识别模型任务（`model.task` 为 `segment` 即分割模型，否则检测）。
  - 检测模型 → `result.boxes` 输出框；分割模型 → `result.masks.xy` 输出多边形。
  - `--seg-as-detect` 开关：分割模型也把每个 mask 的多边形转成**外接矩形**检测框。
  - COCO 输出按开关决定是否带 `segmentation` 字段；始终带 `bbox/area/score`。
  - 输出后写 `classes.txt`（YOLO 场景复用类别映射）。
- **前端 `QT/modules/predict_labels.py`**：新「预测标注」页，归入「标注处理」分组。
  控件：模型文件、images 目录、输出目录、输出格式下拉（三选一）、置信度、以及
  「分割模型输出检测框」复选框开关；带框预览（分割画多边形、检测画矩形）；配置持久化
  （`predict_labels` 节）；后台 `QThread` 推理不阻塞界面。
- **验证**：用真实分割模型（`durian .../seg.pt`）与真实榴莲图片跑通四种场景——
  `yolo-seg`（673 列多边形行）、`seg-as-detect`（5 列检测框行）、`coco`（含 segmentation）、
  `coco + seg-as-detect`（无 segmentation 仅 bbox）；检测模型（`detect.pt`）输出 5 列框；
  GUI worker 离屏端到端（含预览）通过；主窗口 24 模块构建通过；CLI `--help`/退出码正常；
  `py_compile` 通过。

---

## 2026-11-26

### 新增：图片提取「顺序重命名」模式（`tools/extract_images.py`、`QT/modules/extract.py`）

- **场景**：一个大文件夹里多层嵌套、最终很多小文件（图片），且图片名称会重复，需要把
  这些图片提取到一个指定文件夹，并**按顺序重命名**，避免重名冲突。
- **CLI**：`tools/extract_images.py` 新增参数 `--rename-seq`（启用顺序重命名）及配套
  `--prefix`（前缀）、`--width`（补零位数）、`--start`（起始序号）、`--sort`（`name` 文件名
  自然排序 / `mtime` 修改时间）。编号格式 `{前缀}{序号:0{位数}d}{原扩展名}`。
  ```bash
  python tools/extract_images.py -i ./A -o ./out --rename-seq --prefix img_ --width 4 --start 1
  ```
- **前端**：图片提取页「同名冲突」下拉新增「顺序重命名（rename-seq）」；选中后出现并启用
  前缀 / 补零位数 / 起始序号 / 排序四个控件（其余冲突策略下自动禁用）。配置持久化
  （`seq_prefix` / `seq_width` / `seq_start` / `seq_sort`）。
- **实现要点**：复用现有 `extract` 的图片扫描、标签查找、复制/移动、预览、退出码体系，
  只新增一条「排序 → 统一编号」路径，避免重复造一个 300 行近似模块。`ExtractWorker` 新增
  `rename_seq/prefix/width/start_seq/sort_by`（序号参数命名为 `start_seq`，避免覆盖
  `QThread.start`）。标签随图片同步改名为相同新主名，配对不丢失；目标已存在的同名文件跳过。
- **验证**：CLI 重名场景（3 张同名 `pic.jpg` + 不同扩展名）按自然排序输出 `img_001..005`；
  `--with-labels` 同名标签同步改名且内容正确；GUI worker 离屏端到端输出 `im_01..03`；
  UI 下拉启用/禁用切换正确；主窗口构建（23 模块）通过；`py_compile` 通过。

---

## 2026-11-24

### 新增：ISAT JSON → labelImg JSON 转换（`tools/isat2labelimg.py`、`QT/modules/xml2yolo.py`）

- **目的**：把 ISAT 格式标注转成 labelImg / X-AnyLabeling 格式的 JSON 标注，字段名与顺序
  严格对齐用户给定的模板（`version / lastEditTime / lastEditUser / flags / imagePath /
  imageHeight / imageWidth / isLabel / flowVer / ifEncrypt / shapes / imageData`）。
- **新增 `tools/isat2labelimg.py`**：独立 CLI + 复用转换核心 `convert()`。
  - 输入格式自动识别：含 `shapes` 字段 → labelImg 输入（逐字段回写、保留元信息与显示色）；
    含 `objects` 字段 → ISAT 输入（`segmentation` 新版 `[[x,y],...]` / 旧版平铺 `[x,y,x,y,...]`，
    缺失时回退 `bbox`）。
  - 顶点数 ≥ 3 → `shape_type: "polygon"`；2 顶点矩形 → `"rectangle"`。
  - `category` 为纯数字时按 classes 顺序映射成类别名；支持 `"ID:名"` 写法与 `classes.txt` 路径；
    非数字类别原样保留。
  - 退出码：0 全部成功 / 1 有失败 / 2 有验证异常 / 130 中断。
  - **显示色三级优先**（对照模板目录 69 个 + ISAT 目录 899 个标注实测得出）：
    ① 模板实测色（`2-Puncture=[0,255,16]`、`3-Russet=[255,255,24]`）；
    ② `isat.yaml` 声明色（`label=[255,255,127]`、`0-apple=[170,255,255]`、`0/1/2` 等）；
    ③ 兜底色板。保证同类同色、异类异色，且单类别输出与模板完全一致。
  - **幂等**：labelImg 输入再转换时保留 `lastEditTime / lastEditUser / group_id / label_color /
    shape_type / points / description`（含 `null`），可安全用于格式校验与规范化重写。
  - **排版与模板逐字节一致**：2 空格缩进、**CRLF** 换行、**文件末尾无空行**、顶点保留 6 位小数；
    空标注同样写出 `"shapes": []`（不跳过），保证标注集完整、可无损往返。
  - **两套字段集**：模板实测 49 个含 `ifEncrypt`、20 个不含；labelImg 输入按原字段集回写，
    ISAT 输入则按用户指定的模板 `612.json` 输出（含 `ifEncrypt`）。
  - **`lastEditUser`**：模板为标注人（xm/lxj/xyx），ISAT 无此信息；默认输出空串（不臆造），
    可用 `--user/-u` 显式指定；labelImg 输入往返时保留原值。
  - **前端可修改标注人**：`QT/modules/xml2yolo.py` 新增「标注人 lastEditUser」输入框
    （仅 labelImg 输出模式显示，留空写空串），配置持久化；`Xml2YoloWorker` 新增 `edit_user`
    参数并透传 `convert(edit_user=...)`。
  - **命令**：
    ```bash
    python tools/isat2labelimg.py -i ./images -j ./isat -o ./labelimg -c "0-apple,2-Puncture" --user xm
    ```
- **尺寸校正与写后校验**：
  - 标注声明尺寸与图片实际尺寸不一致时——**等比**（宽高比一致，容差 1%）按图片尺寸等比缩放
    顶点并采用图片尺寸，日志 `[已校正]`；**非等比**无法判定方向，判为验证异常。
  - 每个输出文件写出后**读回校验**：逐框比对类别、顶点数、顶点偏差（容差 1px）及尺寸，
    日志给出 `校验 N/N 通过，最大偏差 X.XXpx`；未通过隔离到 `verify_failed/`，不写入正常输出。
  - **安全护栏**：输出目录与输入标注目录相同时打印就地覆盖警告，避免误覆盖源标注。
- **前端集成（`QT/modules/xml2yolo.py`）**：标注格式下拉新增「ISAT JSON → labelImg JSON」。
  选中后自动禁用「输出格式」与「无标注筛选」（不适用），labels 目录改称「输出目录」，并复用
  `tools/isat2labelimg.py` 的 `convert()`；带标注缩略图预览；结束弹「成功/失败/跳过/验证异常」
  统计框，有异常时用警告框提示隔离位置。
- **验证（本轮，全部通过）**：
  - **模板保真 12 项**：字段顺序逐项对齐 `612.json`、shape 键序、顶点 6 位小数、CRLF/无尾空行、
    `lastEditUser` 默认空且 `--user` 生效、899 个真实标注批量转换 0 失败 0 异常、
    899 个输出文件结构全部合规、输出颜色与模板/`isat.yaml` 期望全一致；
    **69/69 个真实模板文件逐字节相同**（labelImg → labelImg 往返）。
  - **CLI/GUI 11 项**：`py_compile` 通过、899 文件输出、`--user` 生效、`--help` 含 `--user`、
    目录不存在时友好软退、**CLI 往返 69/69 逐字节相同**、GUI 模块导入且注册 labelImg 模式、
    既有 `isat2yolo`/`xml2yolo`/`augment`/`label_filter` 无回归。
  - **GUI worker 95 项**：离屏跑通 6 个真实标注（含 5888×4416 大图），预览发射正常、
    worker 统计正确、输出 schema 合规、labelImg 往返 6/6 逐字节相同。

### 诊断：0649 / 0653 标签框大小与位置错误的原因（数据问题，非代码缺陷）

- **现象**：`D:\model\data\apple\10-18\待处理` 中 `apple-00649.jpg` / `apple-00653.jpg`
  转换后框大小变化、位置未正确映射，且自动修复未生效。
- **根因**：这两张图实际为 **1920×1080**，而其标注 JSON 声明尺寸为 **4080×2296**
  （`info.name` 写作 `013.bmp` / `017.bmp`）。二者宽高比一致（约 1.777），属**等比关系**，
  但坐标是按 4080×2296 标注的、图片却是 1920×1080 的降采样版本，坐标空间不匹配。
- **为何原逻辑无法修复**：原 `repair_lines()` 用**越界检测**判定方向。等比缩放不产生越界
  （两套尺寸下坐标都在界内），因此无方向信号可依，原逻辑正确地选择**不盲目改动**并隔离。
- **处理**：新的 `isat2labelimg` 针对此类**等比**不匹配改为确定性处理——按图片实际尺寸等比缩放
  顶点并采用图片尺寸（`[已校正]`），无需依赖越界信号；**非等比**才判为无法判定并隔离。
- **建议**：`待处理` 中 0649/0653 的正确标注应对应 1920×1080 的原图；若需与原 4080×2296
  标注一致，应改用 `images/` 下的原图（该批 4080×2296 图缺 0649/0653）或按 1920×1080 重新标注。

---

## 2026-11-21

### 新增：标注转换后的验证阶段（`tools/xml2yolo.py`、`tools/isat2yolo.py`、`QT/modules/xml2yolo.py`）

- **目的**：转换后自动校验标签是否同步正确，捕捉「标签偏离正确位置」这类坐标偏移。
- **实现**：新增 `verify_roundtrip()`，把每条 YOLO 行**反算回像素坐标**，与原始标注逐条对比，
  报告最大偏差（像素）。含两类检查：
  1. **坐标往返**：转换→反算，验证框数一致、每条偏差 ≤ 1px；
  2. **尺寸交叉验证**：用图片显示尺寸（`read_image_size`，已按 EXIF 旋转）与标注声明尺寸比对，
     捕捉「标注尺寸与图片实际尺寸不一致」——这正是手机竖拍（EXIF 宽高对调）导致标签整体偏移的特征。
- **输出**：每个成功转换的文件日志追加 `[验证通过] …: N/M 框坐标一致（最大偏差 X.XXpx）`
  或 `[验证异常] …: 尺寸不匹配 / 框数不一致 / 第 N 框偏差 X.Xpx`；末尾汇总
  `验证：通过 X 个，异常 Y 个`。前端 GUI 与 CLI 均输出。
- **验证异常的处理**：异常标签**不写入正常 labels**，而是隔离到 `verify_failed/` 子目录
  （位于 labels 目录或标注目录下），日志明确提示「已隔离」。CLI 在有验证异常时以退出码
  **2** 结束（区别于参数错误），GUI 弹**警告框**提示「有 N 个标注验证异常，已隔离到
  verify_failed/ 目录」。正常（无异常）时 CLI 退出码仍为 0，GUI 弹信息框。
- **自动修复**：当异常属于「尺寸不匹配」且图片显示尺寸可用时，新增 `repair_lines()` 会用
  图片显示尺寸（EXIF 校正后）**重新归一化坐标**，再次做坐标往返验证，全部通过即采用修复
  结果并写入正常 labels（计为「自动修复」），不再隔离；仍不通过才隔离。这能把「EXIF 宽高
  对调」这类机械偏移自动纠正，无需人工干预。无法修复（如坐标本身错误、越界被 clamp）仍按
  异常隔离。
- **自动修复方向判定（越界检测）**：修复方向不能盲目判定。`repair_lines()` 用越界检测确定
  方向——坐标若基于正确尺寸，框必然落在图内；基于错误尺寸会大幅越界。仅当「标注尺寸下越界、
  图片尺寸下不越界」才说明坐标基于图片显示尺寸、值得修复；其余情况（标注尺寸正确、或两边都
  越界、或两边都不越界而无法判定）一律返回 `None`、不盲目改动。修复后再做坐标往返验证，
  全部通过才采用。这是「修复后验证」的实质：既验证转换无数学错误，也验证修复方向正确。
- **验证**：正常 VOC / ISAT / seg 场景全部 `[验证通过]`；尺寸宽高对调、EXIF Orientation=6
  场景全部 `[已修复]` 且修复后坐标精确正确；坐标越界等无法修复场景仍隔离到 `verify_failed/`。
  方向判定 7 项单元用例全过（应修/不应修/无法判定/两边越界/seg/无 img_size/尺寸一致）。
  GUI worker 集成验证 `finished` 信号为 4 参数、隔离/修复文件落位、正常 labels 不含异常文件。

### 修复：标注转换中手机竖拍照片标签整体偏移（`tools/xml2yolo.py`、`tools/isat2yolo.py`）

- **现象**：XML / ISAT JSON 标注转 YOLO 时，「有的」标签偏离正确位置——仅带 EXIF 方向的图片
  （手机竖拍，Orientation 5/6/7/8）受影响，普通图片正常。
- **根因**：`read_image_size()` 用裸 `Image.open(...).size` 读尺寸，未按 EXIF 方向旋转。
  标注工具（LabelImg / ISAT）按**显示后**的方向标注，坐标基于旋转后的宽高；而裸 `size`
  返回原始像素宽高（如 300×200 实际应显示为 200×300），归一化时宽高对调，标签整体错位。
- **修复**：`read_image_size()` 改用 `ImageOps.exif_transpose(im).size`，与项目内
  dedup / converter / split / heic2jpg 等已处理 EXIF 的模块保持一致。
  `QT/modules/xml2yolo.py` 的 `Xml2YoloWorker` 通过 `_load_tools_module` 复用同一函数，自动生效。
- **验证**：8 种 Orientation 值（1–8）读数全部等于 `exif_transpose` 结果；端到端回归确认
  VOC XML 检测/分割、ISAT segmentation、ISAT bbox 两点式的坐标反算均与输入一致；
  EXIF=6 缺 size 回退场景由「错位 (53,195,80,255)」恢复为「正确 (80,130,120,170)」。
- **澄清**：ISAT 的 `bbox` 为两点式 `[x1,y1,x2,y2]`，代码解析正确；`md/QT前端使用说明.md`
  中「`[x, y, w, h]`」的描述有误，本次一并更正。

### 标签筛选改为「移动」而非「复制」（`QT/modules/label_filter.py`、`tools/label_filter.py`、`QT/modules/extract.py`）

- **行为变更**：匹配到的标签用 `shutil.move` 移到输出目录，源标签会从「标签文件夹」消失；图片本身不动。
  原先 `dst.write_bytes(lbl.read_bytes())` 为复制。
- **新增 `label_candidates()`**（`extract.py` 与 CLI 各一份，逻辑一致）：列出图片可能对应的所有标签路径（不论是否存在），
  供「源标签已被移走」时仍能判断原本该匹配哪些文件。
- **不再误报缺标签**：同一份源标签只能移动成功一次。后续同名图片的日志标记为
  `[已移走] … 已为另一张同名图片移动过（作为 X），源文件不在了`，不计入「缺标签」，
  避免用户误以为源数据缺失。
- **计数与文案**：`copied` → `moved`，界面/日志/弹窗/CLI 摘要全部改为「移动」；
  异常与 Ctrl+C 的中断提示改为「已移动的标签留在目标文件夹」。
- 约束不变：输出目录必须为空、不得等于或位于标签目录内部（否则下次会把产物当源扫描）。
- **验证**：前端 18 项 + CLI 12 项 + 回归 9 项断言全部通过，含源标签消失、图片不动、
  txt+json 共用主名同时移动、同名图片 `[已移走]` 不误报、真缺标签仍计 missing、
  保留结构、`--ext` 只移指定格式、`find_label_for`/`find_labels_in_dir` 无回归、
  图片提取端到端正常、23 页导航完好。
- 文档：`md/QT前端使用说明.md`（4.4 节）、`md/项目结构说明.md`、`md/CHANGELOG.md`。

### 新增「标签筛选」模块（`QT/modules/label_filter.py`、`QT/modules/extract.py`、`QT/qt.py`）

- **功能**：给三个路径——图片文件夹、标签文件夹、空文件夹，把「与图片匹配的标签」复制到空文件夹。
  用于从大 labels 目录中单独抽出某批图片对应的标注。
- **匹配复用**：把 `extract.py` 里「只在 labels 目录内查找」的部分抽成 `find_label_in_dir()`，
  `find_label_for()` 与「图片提取」继续共用同一套优先级（相对路径优先、层级越深越优先、
  文件名兜底），`extract_images` 已同步。`find_label_for` 新增可选 `exts` 参数（默认不变）。
- **空目录约束**：输出目录必须为空或不存在，非空拒绝执行；同时拒绝「输出等于或位于标签目录内部」，
  防止下次筛选把刚复制出的标签当源。
- **同名不覆盖**：扁平模式下 `s1/a.txt` 与 `s2/a.txt` 会存为 `a.txt` / `a_1.txt`，
  复用 `extract.py` 的 `unique_name()`（按主名判定），两份标注都保留。
- **异常兜底**：`run()` 包装 `_run()`，异常写入 `error_message` 并保证 `finished` 唯一发射，
  界面异常时弹警告框（含已完成数量）并恢复按钮；正常完成弹信息框。
- **接入**：`MODULES` 与 `NAV_GROUPS`「标注处理」组新增该项（现 23 个功能页，
  标注处理 8 项），`start_btn` 由 `add_module` 统一标为 `role=primary`。
- **验证**：27 项功能断言 + 18 项 GUI 集成断言全部通过；含缺标签计数、保留结构、不递归、
  同名不覆盖、相对路径优先、各类路径校验、异常兜底、`finished` 仅发一次；
  `find_label_for` 重构后回归无变化。默认 1080×760 下 23 项导航仍一屏可见（底部余量 12px）。
- 文档：`md/QT前端使用说明.md`（总览表 + 新增 4.4 节，后续小节顺延）、
  `md/CHANGELOG.md`。

### 标签筛选支持 `.json` 标签（`QT/modules/label_filter.py`、`QT/modules/extract.py`、`tools/label_filter.py`）

- **背景**：原先只认 `.txt`，ISAT 等 `.json` 标注抽不出来。
- **新增 `find_labels_in_dir()`**：与 `find_label_in_dir()` 同优先级，但在**同一候选位置**
  返回所有匹配格式。`a.jpg` 同时有 `a.txt` 与 `a.json` 时两个都取，不再因格式优先级丢弃其一；
  只有更高优先级候选命中后才停止，避免跨层级混取。相对路径候选逻辑抽成 `_rel_candidates()` 共用。
- **共用主名**：同一张图片的多个标签复用同一个刚申请到的主名（`a.txt` + `a.json`），
  不会因 `unique_name()` 逐次占名而被拆成 `a_1.json`，破坏与图片的配对。
- **CLI `--ext`**：可重复指定只抽取的格式（`--ext txt` / `--ext json`），容忍前导点与大写；
  不写则两种都抽；不支持的格式返回 `2`。内部统一按 `LABEL_EXTS` 顺序，保证多次运行结果一致。
- **未误取辅助文件**：仍按「与图片同名」匹配，`classes.json` / `info.json` 不会被当标签复制。
- **验证**：前端 18 项 + CLI 15 项 + 回归 10 项断言全部通过，含 txt+json 共用主名、
  仅 json、同名成对加序号、保留结构不误加序号、辅助文件不误取、相对路径优先、
  期望 `--ext` 行为与退出码、前后端文件名/内容/计数完全一致、`extract.py` 的
  `LABEL_EXTS` 未被改动（图片提取行为不变）。
- 文档：`md/QT前端使用说明.md`（4.4 节标签格式与 `--ext` 用法）、
  `md/项目结构说明.md`。

### 修复数据增强的分割标签被截断（`QT/modules/augment.py`、`tools/augment.py`）

- **问题**：`transform_yolo_line` 只按 5 字段（`class cx cy w h`）解析。遇到分割标签
  `class x1 y1 x2 y2 ...` 时，把前 4 个坐标当成 `cx cy w h`，再只写回 4 个值——
  一个 8 坐标的多边形被静默压成一条错误检测框，日志仍显示「成功」，属于无提示的数据损坏。
  仅在「分割数据集 + 勾选几何增强」时触发。
- **修复**：按字段数分流。`4` 个坐标走原检测框逻辑（行为完全不变）；`>=6` 且为偶数个坐标
  按多边形处理，逐点套用同一套映射，点数与顺序保持不变；其余长度（如 5 个坐标）原样返回。
- **抽出 `transform_point(x, y, key)`**：检测框与多边形共用同一份点映射，避免两处各写一套
  再逐渐漂移。前端 `QT/modules/augment.py` 与命令行 `tools/augment.py` 同步修改，两处实现
  逐字符等价（已用 7 组样本 × 6 种 key 交叉比对确认无差异）。
- **验证**：以「像素中心逆映射」比对图像实际变换与坐标映射，5 种几何增强 IoU 均为
  **1.0000**；端到端造带分割标签的数据集跑增强，标签中心与实际目标中心偏差 ≤0.0042
  （约 1 像素）；纯检测数据集路径回归无变化。
- 文档：`md/项目结构说明.md` 补「新增几何增强必须覆盖两种格式」，
  `md/QT前端使用说明.md` 4.9 节补分割标签说明。

---

## 2026-11-17

### 重做前端界面与导航（`QT/qt.py`、`QT/modules/_preview.py`）

- **导航改为左侧分组侧栏**：原顶部标签栏 22 个标签在 820px 窗口下需要 2089px 宽，
  有 13 个功能被藏进滚动箭头，实质上无法访问。改为左侧分组侧栏（标注处理 7 / 图像处理 9 /
  数据集构建 6），22 个功能一屏可见无需滚动。`MODULES` 加载顺序不变，新增 `NAV_GROUPS`
  只管显示分组；未登记的模块自动归入末尾「其他」，新增功能仍只需改两处。
- **设计 token**：颜色集中为 `BG/SURFACE/SIDEBAR/INK/INK_MUTED/INK_FAINT/BORDER/ACCENT`
  等常量，样式表用 `string.Template` 的 `$name` 引用，避免同一色值散落。
- **去掉塑料绿**：移除所有 `qlineargradient` 渐变与整屏绿底，改为暖中性底 `#F6F7F3`、
  白内容区、主色 `#2F6B3C`（白字对比度 6.4:1）。绿色只用于主操作、当前导航项和进度条。
- **主次按钮分层**：原先「浏览」与「开始提取」同样是绿色实心按钮。现在由 `MainWindow`
  统一把各模块的 `start_btn` 标为 `role=primary`（22/22 均遵循此约定），其余按钮为白底描边。
- **表格与勾选框**：表头由绿色底白字改为中性浅底深字；移除把勾选框勾选态覆盖成纯色块的
  `::indicator:checked` 规则，恢复原生对勾（已勾选 35 个深色像素 / 未勾选 0 个，实测可辨）。
- **窗口尺寸稳定**：功能页内容放进内容区滚动区，避免各模块最小高度累加把窗口顶到 1083px；
  默认尺寸 1080×760，侧栏在高度不足时自行滚动。
- **预览占位**：`PreviewBrowser` 空态由灰色实线框改为虚线柔色边框 + 提示文字。
- **分组可折叠**：侧栏分组标题改为可点击的折叠开关（`▸` 收起 / `▾` 展开），收起后该组只留
  一行标题（27px）。全部收起时侧栏内容高度由 625px 降到 97px；折叠单个 7 项分组正好省下
  7 个导航项的高度。折叠状态存进 `ui.collapsed_groups` 重启保留。
  安全联动：要显示的页面若属于已收起的分组，自动展开该组，避免「看不清当前在哪一页」。

### 记住上次打开的功能页（`QT/qt.py`、`config/__init__.py`）

- 启动时自动回到上次离开的功能页；未记录过则回到侧栏首项「标注转换」。
- 折叠分组同样记入 `ui.collapsed_groups`，与页面记忆共存于同一小节。
- 切换功能页即刻写入 `config/config.json` 的 `ui.selected_page`，非正常退出也不丢失；
  关闭窗口时再写一次作为兜底。
- `config` 新增 `save_state(section, data)`：合并写入但不追加历史快照。若复用 `save()`
  会让「切换页面」这类高频状态迅速挤满 `HISTORY_LIMIT` 条历史窗口。
- 顺带修复：原初始页取侧栏第一项，但 `stack` 默认停在 `MODULES` 首项「图片转换」，
  导致启动时侧栏选中「标注转换」、内容区却显示「图片转换」（已实测确认并修正）。
- 若记忆中的页面已不存在（如模块被删），自动回落到侧栏首项，不报错。

### 修复「图片提取」模块的 5 个问题（`QT/modules/extract.py`、`tools/extract_images.py`）

- **崩溃**：前端提取成功后调用 `PreviewBrowser.set_data()` 时传的是 `(thumb, thumb)` 二元组，
  而预览器是单图模式（`dual=False`），导致 `AttributeError` 直接终止进程。改为传单张缩略图。
- **标签互相覆盖**：标签目标名由图片主名推导，扁平输出下 `a.jpg` 与 `a.png` 都会写 `out/a.txt`，
  后一张静默覆盖前一张的标注。冲突判定改为按**主名**（同名不同扩展名也算冲突），
  第二张图片自动改名 `a_1.png`，标签随之命名，两份标注均保留。
- **自我递归**：目标文件夹位于源文件夹内部时，提取产物会被下次扫描当作源图片，文件逐次翻倍。
  新增校验：目标文件夹不能位于源文件夹内部（前端与命令行一致）。
- **异常无反馈**：工作线程原先只逐文件捕获异常，`out.mkdir(...)` 等关键步骤抛错时 `log`/`finished`
  均未发出，界面按钮永久禁用且无提示，只能重启程序。改为 `run()` 用 `try/finally` 兜底，
  保证 `finished` 恰好发出一次；异常时记录「提取过程异常终止：<类型>: <信息>」并报告已处理数量，
  界面弹出「异常终止」提示并恢复按钮。中途失败时同时报告部分进度。
- **标签查找优先级与文档相反**：原实现从最近父目录开始遍历，第一次迭代即裸文件名，
  导致 `labels/z.txt` 抢在 `labels/x/y/z.txt` 之前命中。改为按路径深度从深到浅排列相对路径候选，
  「相对路径」严格优先于「纯文件名」兜底；未指定源文件夹时直接走文件名兜底。
- **同名目录导致图片错位（审查中发现）**：目标位置已有同名**目录**时，`shutil.copy2` 会把图片
  拷进该目录而不是报错，图片与标签路径错位却仍计为成功。主名占用表改为同时统计文件与目录，
  此类情况现在会正常加序号（`d_1.png`）。
- **命令行友好错误与退出码**：原先所有错误都用 `print` 后 `return`，出错时退出码仍为 `0`，
  脚本无法判断成败；未预期异常直接抛出堆栈。改为错误/警告写入 **stderr**、正常摘要写入 **stdout**，
  并统一退出码：`0`=全部成功（跳过不算失败）、`1`=有失败或参数路径错误、`2`=参数格式错误、
  `130`=被 `Ctrl+C` 中断。未预期异常与中断均不打印堆栈，且会报告已完成的数量与结果保留说明。

### 新增「图片提取」模块

- **前端**：新增标签页「图片提取」（`QT/modules/extract.py`，第 22 个标签页）。
- **命令行**：新增 `tools/extract_images.py`。
- **功能**：把一个多层嵌套文件夹（`A/子文件夹/子文件夹/图片`）里的图片提取到目标文件夹。
  - 递归扫描任意层级子文件夹（可关闭，只扫描顶层）
  - 输出方式：扁平输出（默认）/ 保留子文件夹结构
  - 同名冲突处理：`rename`（自动加序号，默认）/ `skip`（跳过）/ `prefix`（加父文件夹名前缀）
  - 可选同时提取同名标签（`.txt` / `.json` / `.xml` / `.yaml` / `.csv`）
  - 复制（默认）或移动文件
  - 支持结果预览、进度条、历史配置记忆、运行日志落盘
- **挂载**：`QT/qt.py` 的 `MODULES` 列表加入 `ExtractModule`（模块总数 22）。
- **文档**：更新 `README.md`、`md/QT前端使用说明.md`（新增 3.21 节）、`md/项目结构说明.md`；新增 `md/图片提取.md`。

### 修复

- 恢复被误改名的启动 logo：`801.png` → `lg.png`（`QT/qt.py` 中 `LOGO_PATHS` 引用 `lg.png`）。

---

## 2026-10-28

### 图片重命名增强（`QT/modules/rename.py`、`tools/rename.py`）

- 标签同步支持多格式：原仅 `.txt`，现支持 `.txt` / `.json` / `.xml` / `.yaml` / `.yml` / `.csv`。
- 新增「仅标签重命名」模式：图片目录为空或不存在时，直接原地重命名标签目录下的标签文件。
- 起始序号语义保持：填多少第一张就是多少。

---

## 2026-10-21

### 新增「标签可视化」模块

- **前端**：新增标签页「标签可视化」（`QT/modules/visualize.py`，第 21 个标签页）。
- **命令行**：新增 `tools/visualize.py`。
- **功能**：把 YOLO 标签（检测框 / 分割多边形）绘制到图片上，便于肉眼检查标注。
  - 自动识别格式：5 字段 = 检测框，>5 奇数 = 分割多边形
  - 类别名优先读 `classes.txt`，支持中文

---

## 2026-10-18

### 新增功能

- **图片缩放**（`QT/modules/resize.py`、`tools/resize_dataset.py`）：缩放到指定尺寸（最长边），保留 polygon 标签（归一化坐标不变，标签原样复制）。
- **类别合并**（`QT/modules/label_merge.py`、`tools/label_merge.py`）：把类别 C 合并到 B，改框 id、删 C 行、后续 id 自动前移重排。
- **类别重命名**（`QT/modules/label_rename.py`、`tools/label_rename.py`）：只改 `classes.txt` 的类别名，框的 class_id 保持不变。
- **标注转换增加 YOLO 分割（seg）输出格式**：ISAT 的 `segmentation` 多边形直接转多边形，XML 的矩形转 4 顶点矩形。

### 修复

- **数据分析闪退**：CSV 被占用（如 Excel 打开）时写入异常未捕获导致线程崩溃；为 `analysis.py` / `label_check.py` / `miss_label.py` 的 CSV 写入增加异常保护。
- **转换与分析口径不一致**：0 个有效框的标注文件统一判定为「无标注」（`isat2yolo.py` / `xml2yolo.py` / `QT/modules/xml2yolo.py`）。
- **ISAT 转换数据丢失**：优先用 `segmentation` 计算外接框，`bbox` 按 `[x1,y1,x2,y2]` 解析，解析失败不再误判为无标注。
- **类别 id 不稳定**：自动收集类别改为按名称自然排序，稳定 class_id。
- **标签映射支持输入类别名称**（自动读 `classes.txt` 解析为 ID）。
- **分割格式缩略图绘制 bug**：seg 用多边形绘制（`cv2.polylines`）。
