"""Causal grayscale and selected-band LK flow with four-frame center alignment."""

import cv2
import numpy as np

from .calibration import centers


def window(previous_box, shape):
    xy = np.asarray(previous_box[:2])
    side = np.asarray(previous_box[2:])
    pad = np.maximum(18, side * .4)
    bounds = np.array(shape[:2][::-1])
    start = np.clip(np.floor(xy-pad).astype(int), 0, bounds-1)
    end = np.clip(np.ceil(xy+side+pad).astype(int), start+1, bounds)
    return tuple(start), tuple(end)

def band_for_target(cube, box):
    """Band with the strongest interior spatial structure and foreground/ring contrast."""
    h, w = cube.shape[:2]
    x, y, bw, bh = box
    yy, xx = np.ogrid[:h, :w]
    # Sampling cell centers uses half-open, zero-based xywh image edges.
    cx = (xx+.5-x)/bw
    cy = (yy+.5-y)/bh
    row = (cy >= 0) & (cy < 1)
    col = (cx >= 0) & (cx < 1)
    inside = row & col
    ring = (cx >= -.25) & (cx < 1.25) & (cy >= -.25) & (cy < 1.25) & ~inside
    points = cube[inside]
    if not len(points):
        return 0
    # Stretching over the object edge is avoided by using only interior pixel pairs.
    pixels = cube.astype(np.float32)
    pairs_x = inside[:, :-1] & inside[:, 1:]
    pairs_y = inside[:-1] & inside[1:]
    horizontal = np.abs(np.diff(pixels, axis=1)[pairs_x]).mean(0) if pairs_x.any() else np.zeros(16)
    vertical = np.abs(np.diff(pixels, axis=0)[pairs_y]).mean(0) if pairs_y.any() else np.zeros(16)
    # Both directional gradients are needed for LK trackability; separability favors object contrast.
    structure = np.sqrt(horizontal * vertical)
    intensity_difference = abs(points.mean(0) - cube[ring].mean(0)) if ring.any() else np.zeros(16)
    return int(np.argmax(structure + .25 * intensity_difference))

def track_points(previous, current, box):
    x, y, w, h = box
    yy, xx = np.ogrid[:previous.shape[0], :previous.shape[1]]
    inside = ((xx+.5 >= x+.08*w) & (xx+.5 < x+.92*w) &
              (yy+.5 >= y+.08*h) & (yy+.5 < y+.92*h))
    mask = inside.astype(np.uint8) * 255
    points = cv2.goodFeaturesToTrack(previous, maxCorners=16, qualityLevel=.025,
                                     minDistance=max(2., min(w,h)/12.), mask=mask, blockSize=3)
    count = 0 if points is None else len(points)
    result = dict(dxdy=np.zeros(2, np.float32), reliable=False, points=count, inliers=0)
    if count < 3:
        return result
    kwargs = dict(winSize=(11,11), maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, .03))
    target, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **kwargs)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, target, None, **kwargs)
    p, q = points[:,0], target[:,0]
    ok = (found.ravel() > 0) & (returned.ravel() > 0) & (np.linalg.norm(back[:,0]-p,axis=1) <= 1.)
    ok &= ((q >= 0) & (q < np.array(previous.shape[::-1]))).all(1)
    delta = (q-p)[ok]
    if len(delta) < 3:
        return result
    middle = np.median(delta,axis=0)
    kept = np.linalg.norm(delta-middle,axis=1) <= max(1., .04*min(w,h))
    n = int(kept.sum())
    result["inliers"] = n
    if n >= 3 and n*2 >= count:
        median = np.median(delta[kept], axis=0)
        if np.all(abs(median) <= np.maximum(5., .75*np.array([w,h]))):
            result.update(dxdy=median.astype(np.float32), reliable=True)
    return result

def local_motion(previous, current, box):
    band = band_for_target(previous, box)
    gray1 = np.rint(previous.mean(2)).astype(np.uint8)
    gray2 = np.rint(current.mean(2)).astype(np.uint8)
    return dict(gray=track_points(gray1, gray2, box),
                spectral=track_points(np.ascontiguousarray(previous[:,:,band]),
                                      np.ascontiguousarray(current[:,:,band]), box)), band

def motion(previous_cube, current_cube, previous_box):
    """Live interface. The two cubes use the native SSTtrack uint8 representation."""
    (x,y), (u,v) = window(previous_box, previous_cube.shape)
    box = np.asarray(previous_box) - [x,y,0,0]
    return local_motion(previous_cube[y:v,x:u], current_cube[y:v,x:u], box)


def consensus(gray, spectral, size, config):
    """Fuse current pair displacements and return confidence per transition."""
    evidence = []
    for m in (gray, spectral):
        weight = np.where(m["reliable"], m["inliers"].astype(float), 0.)
        fraction = np.minimum(1., weight / np.maximum(m["points"], 1))
        evidence.append((weight, fraction))
    (g, gf), (s, sf) = evidence
    total = np.maximum(g + s, 1.)
    move = (g[:, None] * gray["dxdy"] + s[:, None] * spectral["dxdy"]) / total[:, None]
    diff = (gray["dxdy"] - spectral["dxdy"]) / np.maximum(1., config["agreement_fraction"] * size)
    agreement = 1. / (1. + np.sum(diff * diff, axis=1))
    both = (g > 0) & (s > 0)
    confidence = np.where(both, .5 * (gf + sf) * agreement, .5 * (gf + sf))
    return move, confidence

def transported_centers(previous_box, stock, move, confidence, config, depth, consistency=True):
    """At every timestep carry the available previous native centers forward."""
    previous = centers(previous_box)
    native = centers(stock)
    size = previous_box[:, 2:]
    covered = np.zeros(len(stock))
    proposal = np.zeros_like(native)
    path_move = np.zeros_like(native)
    path_confidence = np.ones(len(stock))
    for lag in range(1, min(depth, len(stock)) + 1):
        begin = lag - 1
        stop = len(stock) - begin
        path_move[begin:] += move[:stop]
        path_confidence[begin:] *= confidence[:stop]
        weight = config["retention"] ** begin * path_confidence[begin:]
        if consistency and lag > 1:
            prior_velocity = (path_move[begin:] - move[begin:]) / (lag - 1)
            diff = (move[begin:] - prior_velocity) / np.maximum(1., config["velocity_fraction"] * size[begin:])
            weight = weight / (1. + np.sum(diff * diff, axis=1))
        aligned = previous[:stop] + path_move[begin:]
        proposal[begin:] += weight[:, None] * (aligned - native[begin:])
        covered[begin:] += weight
    offset = proposal / np.maximum(covered[:, None], 1e-12)
    limit = config["max_shift_fraction"] * size
    return np.clip(offset, -limit, limit) * np.minimum(covered, 1.)[:, None]

def ema_offset(previous_box, stock, strength, config):
    """Usual causal EMA of native centers initialized at the annotation."""
    xy = centers(stock)
    filtered = np.empty_like(xy)
    last = centers(previous_box[0])
    for i, current in enumerate(xy):
        last = (1. - strength) * current + strength * last
        filtered[i] = last
    cap = previous_box[:, 2:] * config["max_shift_fraction"]
    return np.clip(filtered - xy, -cap, cap)

def corrections(previous_box, stock, gray, spectral, config):
    motion, confidence = consensus(gray, spectral, previous_box[:, 2:], config)
    depth = config["maximum_lags"]
    available = np.logical_or(gray["reliable"], spectral["reliable"]).astype(float)
    return {
        "motion_compensated_history": transported_centers(previous_box, stock, motion, confidence, config, depth),
        "one_step_consensus": transported_centers(previous_box, stock, motion, confidence, config, 1),
        "four_anchor_uniform_confidence": transported_centers(previous_box, stock, motion, available, config, depth, False),
        "four_anchor_zero_motion": transported_centers(previous_box, stock, np.zeros_like(motion), np.ones_like(available), config, depth, False),
    }
