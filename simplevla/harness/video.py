"""Stream synchronized front and wrist frames to an episode MP4."""

from pathlib import Path
import subprocess
from tempfile import TemporaryFile

import numpy as np


H264_OPTIONS = (
    "-c:v", "libx264", "-preset", "veryfast", "-threads", "1",
    "-crf", "18", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
    "-tag:v", "avc1", "-movflags", "+faststart",
)


def ffmpeg_executable():
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


class EpisodeVideo:
    def __init__(self, path: Path, fps: float, raw):
        self.path = path
        self.partial = path.with_name(f".{path.name}.part")
        self.fps = fps
        self.frames = 0
        height, width, _ = self._frame(raw).shape
        self.log = TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [
                    ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                    "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                    "-framerate", str(fps), "-i", "pipe:0", "-an", "-filter_threads", "1",
                    *H264_OPTIONS, "-f", "mp4", str(self.partial),
                ],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log,
            )
        except BaseException:
            self.log.close()
            raise

    @staticmethod
    def _frame(raw):
        front = raw["agentview_image"][::-1]
        wrist = raw["robot0_eye_in_hand_image"][::-1]
        return np.ascontiguousarray(np.concatenate((front, wrist), axis=1), dtype=np.uint8)

    def append(self, raw):
        self.process.stdin.write(self._frame(raw).tobytes())
        self.frames += 1

    def close(self):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                status = self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise
            if status or not self.partial.is_file() or self.partial.stat().st_size == 0:
                self.log.seek(0)
                error = self.log.read().decode(errors="replace").strip()
                raise RuntimeError(f"video encoding failed (ffmpeg {status}): {error[-500:]}")
            self.partial.replace(self.path)
        finally:
            self.log.close()

    def metadata(self):
        return {
            "path": self.path.name, "frames": self.frames, "fps": self.fps, "codec": "h264",
            "layout": ["front", "wrist"],
            "first_frame_step": 0, "last_frame_step": self.frames - 1,
        }
