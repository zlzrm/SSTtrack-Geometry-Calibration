"""Exploratory scale correction from four first-frame interior patches."""

import cv2
import numpy as np

from .images import cube_region

GRID_Y, GRID_X = np.mgrid[-6:7, -6:7].astype(np.float32)


MODES = ("spectral", "gray")

SITES = np.array([[.25, .25], [.75, .25], [.25, .75], [.75, .75]], np.float32)

STEP = .04

GRID = np.stack([GRID_X, GRID_Y], axis=-1)

RELATIVE = SITES[:, None, None, :] + STEP * GRID

CHANNELS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1],
                     [1, -1, -1, 1]], np.float32) * .25

def patch_images(frame, box):
    """Sample 4x13x13 cell centers; keep out-of-frame sites out of the match."""
    bounds = np.array(frame[0].shape[::-1]) // 4
    x, y, w, h = box
    xy = RELATIVE * np.float32([w, h]) + np.float32([x-.5, y-.5])
    valid = ((xy >= 0) & (xy <= bounds-1)).all(axis=(1, 2, 3))
    begin = np.clip(np.floor(xy.min(axis=(0, 1, 2))).astype(int), 0, bounds-1)
    end = np.clip(np.ceil(xy.max(axis=(0, 1, 2))).astype(int)+1, begin+1, bounds)
    cube = cube_region(frame, begin, end)
    maps = (xy.reshape(52, 13, 2) - begin).astype(np.float32)
    spectra = cv2.remap(cube, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    groups = spectra.reshape(4, 13, 13, 4, 4).mean(axis=-1, dtype=np.float32)
    channels = groups @ CHANNELS.T
    # Relative band-group contrast reduces sensitivity to pixel brightness changes.
    channels[..., 1:] *= 64. / np.maximum(channels[..., :1], 8.)
    return np.ascontiguousarray(channels.transpose(0, 3, 1, 2)), valid

def peak_position(score):
    if score is None:
        return None
    y, x = np.unravel_index(np.argmax(score), score.shape)
    if x == 0 or x == 6 or y == 0 or y == 6 or score[y, x] < .55:
        return None
    rivals = score.copy()
    rivals[y-1:y+2, x-1:x+2] = -np.inf
    if score[y, x] - rivals.max() < .035:
        return None
    return np.array([x-3, y-3], dtype=np.float32) * STEP

def relative_size(shifts, box):
    change = np.zeros(2, dtype=float)
    usable = np.isfinite(shifts).all(axis=1)
    if usable.sum() < 3:
        return change
    # Each pair spans half the original box dimension; common translation cancels.
    pairs = (((0, 1), (2, 3)), ((0, 2), (1, 3)))
    for axis, same_line in enumerate(pairs):
        ratios = [2*(shifts[b, axis]-shifts[a, axis]) for a, b in same_line if usable[a] and usable[b]]
        if ratios and np.ptp(ratios) <= .12:
            change[axis] = np.clip(np.mean(ratios), -.15, .15) * box[2+axis]
    return change

class PartGeometry:
    """Static first-frame landmark templates. The caller supplies its current reported box."""

    def __init__(self, frame, box):
        initial, self.valid = patch_images(frame, box)
        self.templates = np.ascontiguousarray(initial[:, :, 3:10, 3:10])
        self.active = self.templates.std(axis=(-1, -2)) >= np.float32([2., .75, .75, .75])

    def size_change(self, frame, box):
        current, visible = patch_images(frame, box)
        shifts = {mode: np.full((4, 2), np.nan) for mode in MODES}
        for site in np.flatnonzero(visible & self.valid):
            maps = [None]*4
            for channel in np.flatnonzero(self.active[site]):
                maps[channel] = cv2.matchTemplate(current[site, channel], self.templates[site, channel],
                                                  cv2.TM_CCOEFF_NORMED)
            gray = maps[0]
            chromatic = [s for s in maps[1:] if s is not None]
            combined = gray
            if chromatic:
                color = np.mean(chromatic, axis=0)
                combined = color if gray is None else .5*(gray+color)
            for mode, score in (("gray", gray), ("spectral", combined)):
                peak = peak_position(score)
                if peak is not None:
                    shifts[mode][site] = peak
        return {mode: relative_size(shifts[mode], box) for mode in MODES}
