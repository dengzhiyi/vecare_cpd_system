"""把 new_recording 下的 wav 批量压缩为 flac（无损），镜像目录结构。
用法: python compress_recordings.py
并发用 multiprocessing 加速 ffmpeg 调用。
"""
import os
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

SRC = Path(r"F:/chengxu/body_detect/recordings/new_recording")
DST = Path(r"F:/chengxu/body_detect/recordings/new_recording_flac")
FFMPEG = r"D:/ffmpeg-7.1-essentials_build/bin/ffmpeg.exe"

def compress_one(wav: Path) -> tuple:
    rel = wav.relative_to(SRC)
    flac = DST / rel.with_suffix(".flac")
    flac.parent.mkdir(parents=True, exist_ok=True)
    if flac.exists():
        return (rel, flac.stat().st_size, True)  # 已存在，跳过
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(wav),
           "-c:a", "flac", "-compression_level", "8", str(flac)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        return (rel, 0, False)
    return (rel, flac.stat().st_size, True)

def main():
    wavs = sorted(SRC.rglob("*.wav"))
    total = len(wavs)
    print(f"待压缩 {total} 个 wav", flush=True)
    done = 0
    total_bytes = 0
    failures = []
    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(compress_one, w): w for w in wavs}
        for fut in as_completed(futs):
            rel, size, ok = fut.result()
            done += 1
            if ok:
                total_bytes += size
            else:
                failures.append(str(rel))
            if done % 100 == 0:
                print(f"  进度 {done}/{total}  累计 {total_bytes/1073741824:.2f} GB", flush=True)
    print(f"\n完成: {done} 个, 失败 {len(failures)} 个", flush=True)
    print(f"FLAC 总大小: {total_bytes/1073741824:.3f} GB ({total_bytes} bytes)", flush=True)
    if failures:
        print("失败文件:", flush=True)
        for f in failures[:20]:
            print("  ", f, flush=True)

if __name__ == "__main__":
    main()
