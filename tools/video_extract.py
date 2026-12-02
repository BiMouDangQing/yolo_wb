"""视频抽帧工具：按指定间隔（秒）从视频抽取帧，输出为图片。

与前端模块 `QT/modules/video_extract.py` 对应，逻辑保持一致（前端复用本文件的
`extract_frames()` 核心）。

依赖 OpenCV（cv2）。

用法:
    # 单个视频，每 5 秒抽一帧
    python tools/video_extract.py -i ./video.mp4 -o ./frames --interval 5

    # 整个文件夹的所有视频
    python tools/video_extract.py -i ./videos -o ./frames --interval 3

    # 指定输出图片格式与命名前缀
    python tools/video_extract.py -i ./video.mp4 -o ./frames --interval 5 --format jpg --prefix frame_

退出码:
    0   = 全部成功
    1   = 有失败（参数/路径错误、视频打开失败）
    2   = 命令行参数格式错误（argparse 默认）
    130 = 被 Ctrl+C 中断
"""

import argparse
import sys
from pathlib import Path

VIDEO_EXTS = {
    ".MP4", ".AVI", ".MOV", ".MKV", ".FLV", ".WMV", ".WEBM", ".M4V", ".MPG", ".MPEG",
    ".DAV",  # 海康威视录像格式
}

# 输出图片扩展名（cv2.imencode 支持）
IMG_FORMATS = {"jpg": ".jpg", "jpeg": ".jpg", "png": ".png", "bmp": ".bmp"}


def find_videos(path):
    """收集视频文件；单文件返回 [path]，目录递归扫描。"""
    p = Path(path).expanduser()
    if p.is_file():
        return [p] if p.suffix.upper() in VIDEO_EXTS else []
    if not p.is_dir():
        return []
    return sorted(
        f for f in p.rglob("*")
        if f.is_file() and f.suffix.upper() in VIDEO_EXTS
    )


def _video_info(cap):
    """返回 (fps, frame_count, width, height, duration_s)。"""
    import cv2
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0.0
    return fps, frame_count, width, height, duration


def extract_frames(video_path, out_dir, interval=5, fmt="jpg", prefix="frame_",
                   log=print, progress=None):
    """从单个视频每隔 interval 秒抽一帧，输出到 out_dir。

    返回 (saved, total_frames, duration, width, height) 或 None（打开失败）。

    抽帧定位：按「目标时间点 = i * interval 秒」计算对应帧号 = round(t * fps)，
    用 CAP_PROP_POS_FRAMES 精确定位到该帧，避免逐帧解码带来的累积误差。
    """
    import cv2

    video_path = Path(video_path).expanduser()
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log(f"[失败] 无法打开视频：{video_path.name}")
        return None

    try:
        fps, frame_count, width, height, duration = _video_info(cap)
    except Exception as exc:  # noqa: BLE001
        log(f"[失败] 读取视频信息异常：{exc}")
        cap.release()
        return None

    ext = IMG_FORMATS.get(fmt.lower(), ".jpg")
    stem = video_path.stem
    # 计算抽帧时间点（含 0 秒起点）
    times = []
    t = 0.0
    while t <= duration + 1e-6:
        times.append(t)
        t += interval
    # 去重：末帧可能与 duration 重合
    times = [round(t, 6) for t in times]

    saved = 0
    total = len(times)
    for i, t in enumerate(times):
        if progress:
            progress(i + 1, total)
        frame_idx = int(round(t * fps))
        frame_idx = min(frame_idx, max(0, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            # 定位失败回退：逐帧读到目标
            ok, frame = _read_at_frame(cap, frame_idx, frame_count)
        if not ok or frame is None:
            log(f"[跳过] 第 {t:.1f}s（帧 {frame_idx}）读取失败")
            continue
        name = f"{prefix}{stem}_{i:05d}{ext}"
        out_path = out_dir / name
        ok_w = cv2.imwrite(str(out_path), frame)
        if ok_w:
            saved += 1
        else:
            log(f"[失败] 写出失败：{name}")

    cap.release()
    return saved, frame_count, duration, width, height


def _read_at_frame(cap, target_idx, frame_count):
    """逐帧解码到 target_idx（兜底，仅在 set 定位失败时用）。"""
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    frame = None
    ok = True
    while idx <= target_idx and idx < frame_count:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
    return ok, frame


def main() -> None:
    parser = argparse.ArgumentParser(description="按指定间隔从视频抽帧输出图片")
    parser.add_argument("--input", "-i", required=True, help="视频文件或视频文件夹")
    parser.add_argument("--out", "-o", required=True, help="输出目录")
    parser.add_argument("--interval", "-x", type=float, default=5.0,
                        help="抽帧间隔（秒），默认 5")
    parser.add_argument("--format", "-f", default="jpg", choices=list(IMG_FORMATS),
                        help="输出图片格式，默认 jpg")
    parser.add_argument("--prefix", "-p", default="frame_", help="输出文件名前缀")
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("抽帧间隔必须大于 0 秒。")

    videos = find_videos(args.input)
    if not videos:
        print(f"[错误] 没有找到视频：{args.input}", file=sys.stderr)
        sys.exit(1)

    def log(msg):
        print(msg, flush=True)

    total_saved = 0
    failed = 0
    for v in videos:
        log(f"处理视频：{v.name}")
        result = extract_frames(
            v, args.out, interval=args.interval, fmt=args.format,
            prefix=args.prefix, log=log,
        )
        if result is None:
            failed += 1
            continue
        saved, frame_count, duration, width, height = result
        total_saved += saved
        log(f"  → 保存 {saved} 张（时长 {duration:.1f}s，{width}x{height}，"
            f"间隔 {args.interval}s）")

    log(f"\n完成：共 {len(videos)} 个视频，抽帧 {total_saved} 张，失败 {failed} 个。")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
