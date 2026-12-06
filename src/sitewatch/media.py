from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np


def _ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def write_image(path: str | Path, image: np.ndarray) -> None:
    """한글 경로에서도 PNG/JPG를 저장한다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    extension = target.suffix if target.suffix else ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"이미지를 저장할 수 없습니다: {target}")
    target.write_bytes(encoded.tobytes())


def read_image(path: str | Path) -> np.ndarray:
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"이미지를 읽지 못했습니다: {path}")
    return image


def ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(frame)


class VideoSink:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp: Path | None = None
        target = self.path
        if not _ascii_path(self.path):
            self.tmp = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.mp4"
            target = self.tmp
        width, height = int(size[0]), int(size[1])
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
        self._closed = False
        if not self.writer.isOpened():
            raise RuntimeError(f"영상을 저장할 수 없습니다: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(ensure_bgr(frame))

    def close(self) -> None:
        if self._closed:
            return
        self.writer.release()
        self._closed = True
        if self.tmp is not None:
            if self.path.exists():
                self.path.unlink()
            shutil.move(str(self.tmp), str(self.path))

    def __enter__(self) -> VideoSink:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def ffmpeg_candidates() -> list[str]:
    """브라우저용 H.264를 만들 수 있는 ffmpeg를 순서대로 찾는다."""
    candidates: list[str] = []
    system = shutil.which("ffmpeg")
    if system:
        candidates.append(system)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return candidates
    try:
        bundled = get_ffmpeg_exe()
    except (RuntimeError, OSError):
        bundled = None
    if bundled and bundled not in candidates:
        candidates.append(bundled)
    return candidates


def ffmpeg_executable() -> str | None:
    """시스템 ffmpeg가 없으면 함께 설치한 실행 파일을 쓴다."""
    found = ffmpeg_candidates()
    return found[0] if found else None


def _ensure_executable(path: str) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, os.stat(path).st_mode | 0o755)
    except OSError:
        return


def _already_h264(path: Path) -> bool:
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(2_000_000)
        tail = b""
        if size > 2_000_000:
            handle.seek(max(0, size - 2_000_000))
            tail = handle.read()
    sample = head + tail
    return b"avc1" in sample or b"avcC" in sample


def browser_mp4(path: str | Path) -> bool:
    """크롬이 재생할 수 있는 H.264 mp4인지 확인한다."""
    target = Path(path)
    return target.exists() and target.stat().st_size > 0 and _already_h264(target)


def transcode_h264(path: str | Path, crf: int | None = None) -> bool:
    """브라우저에서 재생되도록 mp4v 영상을 H.264로 다시 담는다."""
    target = Path(path)
    if not target.exists() or target.stat().st_size == 0:
        return False
    if _already_h264(target):
        return True
    candidates = ffmpeg_candidates()
    if not candidates:
        return False
    source = target
    copied = None
    if not _ascii_path(target):
        copied = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.mp4"
        shutil.copy(target, copied)
        source = copied
    encoded = False
    for ffmpeg in candidates:
        _ensure_executable(ffmpeg)
        temporary = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.h264.mp4"
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(source),
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-movflags",
            "+faststart",
        ]
        if crf is not None:
            command.extend(["-crf", str(int(crf)), "-tune", "animation"])
        command.append(str(temporary))
        try:
            result = subprocess.run(command, capture_output=True, check=False)
        except OSError:
            result = None
        if result is not None and result.returncode == 0 and temporary.exists() and temporary.stat().st_size > 0:
            try:
                os.replace(temporary, target)
            except OSError:
                try:
                    if target.exists():
                        target.unlink()
                    shutil.move(str(temporary), str(target))
                except OSError:
                    if temporary.exists():
                        temporary.unlink()
                    continue
            encoded = True
            break
        if temporary.exists():
            temporary.unlink()
    if copied is not None and copied.exists():
        copied.unlink()
    return encoded


def release_runtime(pipeline) -> None:
    """변환 전에 검출 모델이 잡고 있던 메모리를 돌려준다."""
    detector = getattr(pipeline, "detector", None)
    close = getattr(detector, "close", None)
    if callable(close):
        close()
    import gc

    gc.collect()
    if os.name == "nt":
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        return


class Capture:
    def __init__(self, source):
        self.source = source
        self.tmp: Path | None = None
        self.cap = self._open(source)

    def _open(self, source):
        if isinstance(source, int):
            capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                raise RuntimeError(f"카메라를 열 수 없습니다: {source}")
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture

        path = Path(str(source))
        capture = cv2.VideoCapture(str(source))
        if capture.isOpened():
            if str(source).startswith(("http://", "https://")):
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        capture.release()
        if path.exists() and not _ascii_path(path):
            self.tmp = Path(tempfile.gettempdir()) / f"sitewatch_in_{uuid.uuid4().hex}{path.suffix or '.mp4'}"
            shutil.copy(path, self.tmp)
            capture = cv2.VideoCapture(str(self.tmp))
            if capture.isOpened():
                return capture
            capture.release()
        raise RuntimeError(f"영상을 열 수 없습니다: {source}")

    def read(self):
        return self.cap.read()

    def get(self, prop):
        return self.cap.get(prop)

    def release(self) -> None:
        self.cap.release()
        if self.tmp is not None and self.tmp.exists():
            self.tmp.unlink()
            self.tmp = None

    def __enter__(self) -> Capture:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def parse_source(value):
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


def first_frame(source) -> np.ndarray:
    with Capture(parse_source(source)) as capture:
        ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("첫 프레임을 읽지 못했습니다.")
    return ensure_bgr(frame)
