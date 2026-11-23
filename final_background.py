"""Use the same visible static support for all benchmark methods."""
import cv2
import numpy as np

from experiments.a0.model import rotation_at


def orientations(omega, fps):
    matrices = [np.eye(3)]
    for speed in omega[1:]:
        matrices.append(rotation_at(speed, 1 / fps) @ matrices[-1])
    return np.array(matrices)


def rays(pixels, calibration):
    return np.c_[(pixels - calibration[:, 2:]) / calibration[:, :2], np.ones(len(pixels))]


def virtual_support(pixels, depth, calibration, rotations, depth_scale):
    camera = rays(pixels, calibration) * (depth_scale * depth[:, None])
    return np.einsum("tji,tj->ti", rotations, camera)


def image_support(seq, data, cfg, start, end, inlier_tracks=None):
    """Track a virtual fixed point with dense static RGB correspondences.

    The depths and instance masks are from VKITTI. No background images,
    masks, or depths from [start, end) enter this computation.
    """
    k = data["k"]
    R = orientations(data["omega"], cfg["fps"])
    scale = cfg["static_depth_scale"]
    pixels = np.full((len(k), 2), np.nan)
    depth = np.full(len(k), np.nan)
    pixels[0] = data["annotated"][0, 1]
    depth[0] = data["static_z"][0]
    state = scale * depth[0] * rays(pixels[:1], k[:1])[0]
    last = 0
    before_pause = {}
    resets = []
    events = []
    for i, frame in enumerate(data["frames"]):
        if start <= i < end:
            continue
        image = cv2.cvtColor(seq.rgb(int(frame)), cv2.COLOR_BGR2GRAY)
        if i == 0:
            previous_image = image
            continue
        if last == i - 1:
            old_frame = int(data["frames"][last])
            t, points = pair_shift(previous_image, image, seq.depth(old_frame),
                                   seq.mask(old_frame) == 0, k[last], k[i],
                                   R[i] @ R[last].T, scale)
            if t is None:
                continue
            state = R[i] @ R[last].T @ state + t
        else:
            # Compare the first visible frame with stored pre-gap keyframes.
            found = []
            now = sift(image)
            for key, (old_image, old_state) in before_pause.items():
                frame_id = int(data["frames"][key])
                relative = R[i] @ R[key].T
                t, matches = pair_shift(old_image, image, seq.depth(frame_id),
                                        seq.mask(frame_id) == 0, k[key], k[i], relative,
                                        scale, feature_pairs=(sift(old_image), now))
                if t is not None and len(matches) >= 24:
                    found.append((len(matches), key, relative @ old_state + t, matches))
            if found:
                count, key, state, points = max(found, key=lambda match: (match[0], match[1]))
                events.append({"index": i, "key": key, "inliers": count})
            else:
                # The new origin has an unknown offset from the old map.
                z = seq.depth(int(frame))
                mask = seq.mask(int(frame)) == 0
                v, u = np.nonzero(mask & (z > 400) & (z < 6000))
                if not len(u):
                    continue
                closest = np.argmin((u - k[i, 2])**2 + (v - k[i, 3])**2)
                xy = np.array([u[closest], v[closest]], float)
                state = scale * z[v[closest], u[closest]] / 100 * rays(xy[None], k[i:i+1])[0]
                resets.append(i)
                points = None
        if state[2] <= 0 or not np.isfinite(state).all():
            continue
        pixels[i] = state[:2] / state[2] * k[i, :2] + k[i, 2:]
        depth[i] = state[2] / scale
        if inlier_tracks is not None and points is not None:
            inlier_tracks[i] = points
        if i in (start - 7, start - 4, start - 2, start - 1):
            before_pause[i] = (image, state.copy())
        last, previous_image = i, image
    return pixels, depth, resets, events


def sift(gray):
    keys, descriptors = cv2.SIFT_create(nfeatures=2400).detectAndCompute(gray, None)
    return np.array([key.pt for key in keys], dtype=float).reshape(-1, 2), descriptors


def pair_shift(old, new, depth, mask, k0, k1, rotation, scale, feature_pairs=None):
    """Estimate translation and return the image coordinates of its inliers."""
    valid = cv2.erode((mask & (depth >= 400) & (depth <= 12000)).astype("uint8"),
                     np.ones((5, 5), np.uint8))
    if feature_pairs is None:
        corners = cv2.goodFeaturesToTrack(old, 650, .01, 9, mask=valid, blockSize=5)
        if corners is None:
            return None, None
        params = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
        end, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, corners, None, **params)
        if end is None:
            return None, None
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(new, old, end, None, **params)
        if back is None:
            return None, None
        keep = (ok[:, 0].astype(bool) & ok_back[:, 0].astype(bool)
                & (np.linalg.norm(back[:, 0] - corners[:, 0], axis=1) < .65))
        source, target = corners[keep, 0], end[keep, 0]
    else:
        (a, desc0), (b, desc1) = feature_pairs
        if desc0 is None or desc1 is None or min(len(desc0), len(desc1)) < 2:
            return None, None
        finder = cv2.BFMatcher(cv2.NORM_L2)
        reverse = {m.queryIdx: m.trainIdx for m in finder.match(desc1, desc0)}
        pairs = [(m.queryIdx, m.trainIdx) for m, n in finder.knnMatch(desc0, desc1, k=2)
                 if m.distance < .78 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
        if not pairs:
            return None, None
        ia, ib = np.asarray(pairs).T
        source, target = a[ia], b[ib]
    ix = np.rint(source).astype(int)
    u = ix[:, 0].clip(0, depth.shape[1] - 1)
    v = ix[:, 1].clip(0, depth.shape[0] - 1)
    usable = valid[v, u] != 0
    source, target = source[usable], target[usable]
    if len(source) < 12:
        return None, None
    metric = depth[v[usable], u[usable]] / 100 * scale
    cloud = np.c_[(source - k0[2:]) / k0[:2], np.ones(len(source))] * metric[:, None]
    K = np.array([[k1[0], 0, k1[2]], [0, k1[1], k1[3]], [0, 0, 1.]])
    ok, _, _, inliers = cv2.solvePnPRansac(cloud, target.astype(float), K, None,
                                          iterationsCount=200, reprojectionError=2.,
                                          confidence=.995, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(inliers) < 12:
        return None, None
    xy = (target - k1[2:]) / k1[:2]
    A = np.repeat(np.eye(3)[None, :2], len(cloud), axis=0)
    A[:, :, 2] = -xy
    rotated = cloud @ rotation.T
    rhs = -np.einsum("tij,tj->ti", A, rotated).ravel()
    matrix = A.reshape(-1, 3)
    good = np.zeros(len(cloud), bool)
    good[inliers.ravel()] = True
    rows = np.repeat(good, 2)
    t = np.linalg.lstsq(matrix[rows], rhs[rows], rcond=None)[0]
    for _ in range(4):
        point = rotated + t
        err = np.linalg.norm((point[:, :2] / np.maximum(point[:, 2:], .2) - xy) * k1[:2], axis=1)
        weight = np.repeat(np.sqrt(good * np.minimum(1, 1 / np.maximum(err, 1e-8)))
                           / np.maximum(point[:, 2], 1), 2)
        t = np.linalg.lstsq(matrix * weight[:, None], rhs * weight, rcond=None)[0]
    return t, target[good]
