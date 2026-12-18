"""Read an uploaded video straight from memory.

OpenCV can only open a video from a file path, and the app never writes frames
to disk, so this uses PyAV (already installed with streamlit-webrtc).
"""
import av
import numpy as np


class VideoError(Exception):
    """The file is damaged or is not a video."""


class VideoReader:
    """Frames of a video, in order, starting at `start` seconds.

    Frames are BGR, upright (phones store portrait videos sideways with a
    rotation flag) and at most `max_side` pixels on the longer side.
    """

    def __init__(self, file, start=0.0, max_side=1280):
        self.max_side = max_side
        try:
            self.container = av.open(file)
        except av.error.FFmpegError as e:
            raise VideoError(str(e)) from e
        if not self.container.streams.video:
            self.container.close()
            raise VideoError("no video stream")
        stream = self.container.streams.video[0]
        stream.thread_type = "AUTO"  # decode on several threads
        self.offset = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        # Length in seconds, or None when the file does not say (some WebM recordings).
        self.duration = self.container.duration / av.time_base if self.container.duration else None
        if start > 0:
            self.container.seek(int((start + self.offset) * av.time_base))  # lands on a key frame at or before it
        self.frames = self.container.decode(stream)

    def read(self, after=0.0):
        """(time in seconds, image) of the first frame at or after `after`, or
        None at the end of the video. Skipped frames are not converted."""
        try:
            for frame in self.frames:
                t = (frame.time or 0.0) - self.offset
                if t >= after:
                    return t, self._image(frame)
        except av.error.FFmpegError as e:
            raise VideoError(str(e)) from e
        return None

    def _image(self, frame):
        scale = min(1.0, self.max_side / max(frame.width, frame.height))
        img = frame.to_ndarray(format="bgr24", width=round(frame.width * scale), height=round(frame.height * scale))
        turns = round(frame.rotation / 90) % 4  # the flag is in degrees counterclockwise, like np.rot90
        return np.ascontiguousarray(np.rot90(img, turns)) if turns else img

    def close(self):
        self.container.close()
