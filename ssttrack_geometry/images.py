"""Decode the 4-by-4 single-sensor mosaic in SSTtrack band order."""

from pathlib import Path

import cv2
import numpy as np


def raw_frame(path):
    source = cv2.imdecode(np.fromfile(path,np.uint8), cv2.IMREAD_UNCHANGED)
    if source is None or source.ndim != 2 or any(s % 4 for s in source.shape):
        raise ValueError(f"Expected a 4x4 HSI mosaic: {path}")
    maximum = int(source.max())
    # Apply the official per-frame scaling only to the local image region actually used.
    lut = (np.arange(maximum+1,dtype=np.float64)/max(1,maximum)*255).astype(np.uint8)
    return source,lut

def cube_region(frame, start, end):
    raw,lut = frame
    x,y = start
    u,v = end
    patch = raw[y*4:v*4, x*4:u*4]
    return lut[patch.reshape(v-y,4,u-x,4).transpose(0,2,1,3).reshape(v-y,u-x,16)]


def as_mosaic(cube):
    """Lossless rearrangement of an already normalized SSTtrack cube; no new intensity normalization."""
    height,width,bands=cube.shape
    if bands!=16 or cube.dtype!=np.uint8:
        raise ValueError("Expected SSTtrack's native normalized uint8 cube with 16 bands")
    raw=cube.reshape(height,width,4,4).transpose(0,2,1,3).reshape(4*height,4*width)
    return raw,np.arange(256,dtype=np.uint8)


def read_hsi(path):
    frame = raw_frame(Path(path))
    height, width = np.array(frame[0].shape) // 4
    return cube_region(frame, (0, 0), (width, height))
