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


def _probe_readable_frames(cap, declared_frames):
    """探测真实可读的帧数（DAV 声明帧数可能大于实际可解码内容）。

    视频完整时：读最后一帧成功，直接返回 declared_frames（代价极小）。
    视频截断/损坏时：用二分定位最后一个可读帧，返回可读帧数。
    """
    import cv2
    n = int(declared_frames)
    if n <= 0:
        return 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
    ok, frame = cap.read()
    if ok and frame is not None:
        return n
    # 二分找最后一个可读帧
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if ok and frame is not None:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def extract_frames(video_path, out_dir, interval=5, fmt="jpg", prefix="frame_",
                   log=print, progress=None):
    """从单个视频每隔 interval 秒抽一帧，输出到 out_dir。

    返回 (saved, total_frames, duration, width, height) 或 None（打开失败）。

    抽帧定位：按「目标时间点 = i * interval 秒」计算对应帧号 = round(t * fps)，
    用 CAP_PROP_POS_FRAMES 精确定位到该帧，避免逐帧解码带来的累积误差。

    截断/损坏处理：先探测真实可读帧数（而非信声明帧数），超出真实可读范围的
    最后一个抽帧点会兜底抽取真实最后一帧，不会连续跳过。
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

    # 探测真实可读帧数（截断视频的声明帧数不可信）
    readable = _probe_readable_frames(cap, frame_count)
    if readable < frame_count:
        missing = frame_count - readable
        # 只差少量结尾帧属于正常抖动，不提示；截断明显时才提示「损坏」
        if missing > max(2, frame_count * 0.01):
            log(f"[提示] 视频声明 {frame_count} 帧（{duration:.1f}s），实际可读 {readable} 帧"
                f"（{readable / fps:.1f}s），后半段可能损坏，将按可读范围抽帧。")
    # 用真实可读帧数重算有效时长
    effective_duration = readable / fps if fps > 0 else 0.0
    last_readable_idx = max(0, readable - 1)

    ext = IMG_FORMATS.get(fmt.lower(), ".jpg")
    stem = video_path.stem
    # 计算抽帧时间点（含 0 秒起点），都 clamp 到可读范围内
    times = []
    t = 0.0
    while t <= effective_duration + 1e-6:
        times.append(t)
        t += interval
    # 若最后一个点没落在可读末帧（因浮点/边界），补一个末帧兜底点
    if times and round(times[-1], 6) < round(effective_duration, 6):
        times.append(round(effective_duration, 6))
    times = [round(t, 6) for t in times]

    saved = 0
    total = len(times)
    for i, t in enumerate(times):
        if progress:
            progress(i + 1, total)
        frame_idx = int(round(t * fps))
        frame_idx = min(frame_idx, last_readable_idx)
        ok, frame = _read_frame_robust(cap, frame_idx, readable)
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


def _read_frame_robust(cap, frame_idx, frame_count):
    """读取指定帧；失败时向前递减重试（DAV 结尾帧经常读不到）。

    结尾抽帧点若因帧号越界/边界读不到，会向前回退到真实可读的最后一帧，
    保证结尾帧不丢失，而不是直接跳过。
    """
    import cv2
    idx = min(int(frame_idx), max(0, int(frame_count) - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok and frame is not None:
        return True, frame
    # 回退重试：最多向前回退 5 帧
    for back in range(1, 6):
        retry = idx - back
        if retry < 0:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, retry)
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
    # 仍失败：从头逐帧兜底到目标（定位彻底失效时）
    return _read_at_frame(cap, idx, frame_count)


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
