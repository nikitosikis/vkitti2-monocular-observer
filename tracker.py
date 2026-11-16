"""CPU pyramidal Lucas–Kanade with forward/backward validation."""
from time import perf_counter
import cv2
import numpy as np


LK = dict(winSize=(23, 23), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, .01))


def recover_patch(reference, current, point):
    """Re-detect a briefly lost feature from a saved image patch."""
    radius, search = 6, 54
    x,y = np.rint(point).astype(int)
    h,w = current.shape
    if not (radius <= x < w-radius and radius <= y < h-radius):
        return None
    patch = cv2.getRectSubPix(reference,(2*radius+1,2*radius+1),tuple(map(float,point)))
    if patch.std() < 7:
        return None
    left,right = max(0,x-search),min(w,x+search+1)
    top,bottom = max(0,y-search),min(h,y+search+1)
    scores = cv2.matchTemplate(current[top:bottom,left:right],patch,cv2.TM_CCOEFF_NORMED)
    _, score, _, (col,row) = cv2.minMaxLoc(scores)
    if score < .79:
        return None
    scores[max(row-5,0):row+6,max(col-5,0):col+6] = -1
    if score-float(scores.max()) < .045:
        return None
    guess = np.array([[[left+col+radius,top+row+radius]]],dtype=np.float32)
    seed = np.asarray(point,dtype=np.float32).reshape(1,1,2)
    # At re-detection the template already chose a neighborhood. Refine at
    # its own scale so that large background areas cannot dominate the fit.
    options = dict(LK,maxLevel=0,winSize=(13,13),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    end, ok, _ = cv2.calcOpticalFlowPyrLK(reference,current,seed,guess,**options)
    if end is None or not ok[0,0]:
        return None
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current,reference,end,seed.copy(),**options)
    if back is not None and ok_back[0,0] and np.linalg.norm(back-seed) <= .8:
        return end[0,0]
    return None


def track(sequence, anchors, max_roundtrip):
    # Both modes use the same annotated initial pixels. After that, the
    # tracker sees grayscale images only. A rejected point can return on a
    # confident patch match to its last accepted RGB image.
    output = np.full_like(anchors.pixels, np.nan)
    output[0] = np.rint(anchors.pixels[0])
    roundtrip = np.full(output.shape[:2], np.nan)
    times_ms = []
    reacquired = np.zeros(output.shape[:2], dtype=bool)
    previous = cv2.cvtColor(sequence.rgb(anchors.frames[0]), cv2.COLOR_BGR2GRAY)
    references = [previous] * output.shape[1]
    last_seen = np.zeros(output.shape[1],dtype=int)
    for i, frame_id in enumerate(anchors.frames[1:], 1):
        current = cv2.cvtColor(sequence.rgb(frame_id), cv2.COLOR_BGR2GRAY)
        t0 = perf_counter()
        active = np.flatnonzero(np.isfinite(output[i-1, :, 0]))
        if len(active):
            start = output[i-1, active].astype(np.float32)[:, None]
            # A causal pixel displacement gives the local search an initial
            # guess. Fast motion near an image edge can defeat unseeded LK.
            guess = start.copy()
            if i >= 2:
                displacement = output[i-1, active]-output[i-2, active]
                guess[:, 0] += np.nan_to_num(displacement, nan=0).astype(np.float32)
            flags = cv2.OPTFLOW_USE_INITIAL_FLOW
            end, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, guess, flags=flags, **LK)
            if end is not None:
                back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, end, start.copy(), flags=flags, **LK)
                if back is not None:
                    error = np.linalg.norm(back[:, 0]-start[:, 0], axis=1)
                    roundtrip[i, active] = error
                    h, w = current.shape
                    x, y = end[:, 0].T
                    valid = (forward[:, 0].astype(bool) & backward[:, 0].astype(bool)
                             & (error <= max_roundtrip) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
                    output[i, active[valid]] = end[valid, 0]
        for point in np.flatnonzero(~np.isfinite(output[i,:,0])):
            last = last_seen[point]
            if 1 <= i-last <= 15:
                recovered = recover_patch(references[point],current,output[last,point])
                if recovered is not None:
                    output[i,point] = recovered
                    reacquired[i,point] = True
        for point in np.flatnonzero(np.isfinite(output[i,:,0])):
            references[point] = current
            last_seen[point] = i
        previous = current
        times_ms.append((perf_counter()-t0)*1000)
    return output, roundtrip, times_ms, reacquired
