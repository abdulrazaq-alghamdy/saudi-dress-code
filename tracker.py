"""Keep the same number for the same person across camera frames.

Without this, a person standing in front of the camera for a minute is saved
in every frame and the dashboard counts them dozens of times.

Each new box is matched to the box from the last frames that overlaps it most
(IoU = overlap area / union area). A person keeps their number while they stay
in view; after `max_missed` frames without a match the number is dropped, so
someone who leaves and comes back later gets a new number.

The number is anonymous and only lives while the camera runs: nothing about
the person's appearance is stored, so nobody is identified.
"""


def iou(a, b):
    """Overlap between two boxes (x1, y1, x2, y2), from 0 (none) to 1 (same box)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class Tracker:
    def __init__(self, min_iou=0.3, max_missed=15):
        self.min_iou = min_iou        # boxes overlapping less than this are different people
        self.max_missed = max_missed  # frames a person may be out of view (~5 s at 3 FPS)
        self.tracks = {}              # id -> (last box, frames since last seen)
        self.next_id = 1

    def update(self, boxes):
        """Return one id per box, in the same order as `boxes`."""
        pairs = sorted(((iou(box, last), i, tid) for i, box in enumerate(boxes)
                        for tid, (last, _) in self.tracks.items()), reverse=True)
        ids, used = [None] * len(boxes), set()
        for score, i, tid in pairs:  # best overlaps first
            if score < self.min_iou:
                break
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i, tid in enumerate(ids):  # unmatched boxes are new people
            if tid is None:
                ids[i] = self.next_id
                self.next_id += 1

        for tid in list(self.tracks):  # forget people not seen for a while
            if tid not in ids:
                last, missed = self.tracks[tid]
                if missed + 1 > self.max_missed:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (last, missed + 1)
        for box, tid in zip(boxes, ids):
            self.tracks[tid] = (box, 0)
        return ids

    def seen(self):
        """How many different people this tracker has numbered."""
        return self.next_id - 1
