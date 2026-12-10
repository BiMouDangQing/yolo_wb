"""视频处理命令行工具：把 DAV（海康威视录像）转成常规 MP4，并检测丢帧。

与前端模块 `QT/modules/video_process.py` 对应，逻辑保持一致（前端复用本文件的
`convert_dav()` 核心）。

依赖 OpenCV（cv2）。编码用 mp4v（MPEG-4 Part 2）——本环境 ffmpeg 后端缺 OpenH264
库，H.264 编码器不可用，mp4v 是唯一可用且能生成标准可播放 MP4 的编码器。

用法:
    # 单个 DAV 转 MP4
    python tools/video_process.py -i ./video.dav -o ./out

    # 整个文件夹批量转换（递归扫描 .dav）
    python tools/video_process.py -i ./videos -o ./out

退出码:
    0   = 全部成功（丢帧不算失败，只报告）
    1   = 有失败（参数/路径错误、视频打开失败、写出失败）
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
    """探测真实可读的帧数（DAV 声明帧数可能大于实际可解码内容）。"""
    import cv2
    n = int(declared_frames)
    if n <= 0:
        return 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
    ok, frame = cap.read()
    if ok and frame is not None:
        return n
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


def convert_dav(video_path, out_dir, log=print, progress=None):
    """把单个视频（DAV 等）转成 MP4，并检测丢帧。

    返回 dict：
        - ok: 是否成功
        - input_frames: 声明总帧数
        - readable_frames: 探测到的真实可读帧数
        - written_frames: 实际写入帧数
        - lost_frames: 丢失帧数
        - lost_ratio: 丢帧率（0~1）
        - bad_frames: 坏帧数（读取失败被跳过的帧数）
        - truncated_frames: 尾段缺失数（声明帧数中不可解码的部分）
        - fps / width / height / duration: 视频信息
        - out_path: 输出 MP4 路径
    打开失败返回 None。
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

    # 探测真实可读帧数
    readable = _probe_readable_frames(cap, frame_count)
    if readable < frame_count:
        missing = frame_count - readable
        if missing > max(2, frame_count * 0.01):
            log(f"[提示] {video_path.name} 声明 {frame_count} 帧，实际可读 {readable} 帧"
                f"（缺 {missing} 帧 / {missing / frame_count * 100:.1f}%），后半段可能损坏。")

    out_path = out_dir / (video_path.stem + ".mp4")
    # mp4v 是当前环境唯一可用的 MP4 编码器（缺 OpenH264，H.264 不可用）
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        log(f"[失败] 无法创建 MP4 编码器：{video_path.name}")
        cap.release()
        return None

    written = 0
    bad_frames = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    total = readable
    idx = 0
    while idx < total:
        if progress:
            progress(idx + 1, total)
        ok, frame = cap.read()
        if not ok or frame is None:
            bad_frames += 1
            idx += 1
            continue
        writer.write(frame)
        written += 1
        idx += 1

    writer.release()
    cap.release()

    if bad_frames > 0:
        log(f"[警告] {video_path.name} 跳过 {bad_frames} 个坏帧（读取失败，继续转换）。")

    # 丢帧 = 声明总帧数 - 实际写出帧数（截断视频的「声明帧数」本身不可信）
    lost = max(0, frame_count - written)
    lost_ratio = lost / frame_count if frame_count > 0 else 0.0
    truncated_frames = max(0, frame_count - readable)

    result = {
        "ok": True,
        "input_frames": frame_count,
        "readable_frames": readable,
        "written_frames": written,
        "lost_frames": lost,
        "lost_ratio": lost_ratio,
        "bad_frames": bad_frames,
        "truncated_frames": truncated_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration,
        "out_path": out_path,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="把 DAV 视频转成 MP4，并检测丢帧")
    parser.add_argument("--input", "-i", required=True, help="视频文件或视频文件夹")
    parser.add_argument("--out", "-o", required=True, help="输出目录")
    args = parser.parse_args()

    videos = find_videos(args.input)
    if not videos:
        print(f"[错误] 没有找到视频：{args.input}", file=sys.stderr)
        sys.exit(1)

    def log(msg):
        print(msg, flush=True)

    ok_count = 0
    fail_count = 0
    for v in videos:
        log(f"处理视频：{v.name}")
        result = convert_dav(v, args.out, log=log)
        if result is None or not result.get("ok"):
            fail_count += 1
            continue
        ok_count += 1
        r = result
        if r["lost_frames"] > 0:
            log(f"  → {r['written_frames']}/{r['readable_frames']} 帧，"
                f"坏帧 {r['bad_frames']}，尾段缺失 {r['truncated_frames']}，"
                f"共丢帧 {r['lost_frames']}（{r['lost_ratio'] * 100:.2f}%）")
        else:
            log(f"  → 完整 {r['written_frames']} 帧，无丢帧")
        log(f"  输出：{r['out_path']}")

    log(f"\n完成：转换 {ok_count} 个，失败 {fail_count} 个。")
    if fail_count:
        sys.exit(1)


if __name__ == "__main__":
    main()
