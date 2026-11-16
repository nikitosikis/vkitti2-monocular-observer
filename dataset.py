"""One synchronized VKITTI 2 camera and reference tracks of rigid 3D points."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def rows(path):
    with path.open(encoding='utf-8') as stream:
        names = next(stream).split()
        for line in stream:
            if line.strip():
                yield dict(zip(names, line.split(), strict=True))


def vector(row, names):
    return np.array([float(row[name]) for name in names])


def orientation(row, space):
    yaw, pitch, roll = vector(row, [f'rotation_{space}_space_{a}' for a in 'yxz'])
    y, x, z = np.cos([yaw, pitch, roll])
    sy, sx, sz = np.sin([yaw, pitch, roll])
    return (np.array([[y, 0, sy], [0, 1, 0], [-sy, 0, y]])
            @ np.array([[1, 0, 0], [0, x, -sx], [0, sx, x]])
            @ np.array([[z, -sz, 0], [sz, z, 0], [0, 0, 1]]))


def project(points, k):
    return points[..., :2] / points[..., 2:3] * k[..., :2] + k[..., 2:]


def to_camera(extrinsic, points):
    return np.einsum('...ij,...j->...i', extrinsic[..., :3, :3], points) + extrinsic[..., :3, 3]


@dataclass
class Anchors:
    frames: np.ndarray
    vehicle: int
    pixels: np.ndarray          # target, primary static support, other labeled static points
    axial: np.ndarray           # optical-axis Z, in meters, same geometric points
    target_raster_z: np.ndarray # independent raster depth at the annotated target pixel
    target_visible: np.ndarray  # verified by depth and instance ID
    static_visible: np.ndarray
    target_world: np.ndarray
    camera_velocity: np.ndarray # diagnosis only
    target_velocity: np.ndarray # signed like the observer, expressed in the camera
    omega: np.ndarray
    k: np.ndarray
    checks: dict


class Sequence:
    def __init__(self, root, scene, camera):
        self.root = root / scene / 'clone'
        self.camera = camera
        self.id = scene
        self.rgb_dir = self.root / 'frames' / 'rgb' / f'Camera_{camera}'
        self.depth_dir = self.root / 'frames' / 'depth' / f'Camera_{camera}'
        mask_dir = self.root / 'frames' / 'instanceSegmentation' / f'Camera_{camera}'
        self.mask_dir = mask_dir if mask_dir.exists() else self.root / 'frames' / 'instancesegmentation' / f'Camera_{camera}'
        self.poses = {}
        for row in rows(self.root / 'pose.txt'):
            if int(row['cameraID']) == camera:
                self.poses[int(row['frame']), int(row['trackID'])] = row
        self.boxes = {}
        for row in rows(self.root / 'bbox.txt'):
            if int(row['cameraID']) == camera:
                self.boxes[int(row['frame']), int(row['trackID'])] = row
        self.k = {int(f): np.array(k) for f, cam, *k in np.loadtxt(self.root/'intrinsic.txt', skiprows=1) if int(cam)==camera}
        self.extrinsic = {int(f): np.array(e).reshape(4, 4) for f, cam, *e in np.loadtxt(self.root/'extrinsic.txt', skiprows=1) if int(cam)==camera}
        self.ids = sorted(int(p.stem[-5:]) for p in self.rgb_dir.glob('rgb_*.jpg')
                          if self.depth_path(int(p.stem[-5:])).is_file() and self.mask_path(int(p.stem[-5:])).is_file())
        if not self.ids:
            raise FileNotFoundError(f'No synchronized RGB/depth/mask frames in {self.root}')

    def rgb(self, frame):
        path = self.rgb_dir/f'rgb_{frame:05d}.jpg'
        result = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if result is None:
            raise ValueError(f'Cannot decode {path}')
        return result

    def depth_path(self, frame):
        return self.depth_dir/f'depth_{frame:05d}.png'

    def mask_path(self, frame):
        return self.mask_dir/f'instancegt_{frame:05d}.png'

    def depth(self, frame):
        image = cv2.imdecode(np.fromfile(self.depth_path(frame), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16 or image.ndim != 2:
            raise ValueError(f'Expected single channel uint16 depth at {self.depth_path(frame)}')
        return image

    def mask(self, frame):
        # Keep PNG palette indices. OpenCV expands palettes into display colors.
        with Image.open(self.mask_path(frame)) as image:
            if image.mode not in ('P', 'L'):
                raise ValueError(f'Expected VKITTI instance indices, got {image.mode}')
            return np.asarray(image)


def corners(gray, mask, count):
    interior = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), dtype=np.uint8))
    interior[:12] = interior[-12:] = 0
    interior[:, :12] = interior[:, -12:] = 0
    points = cv2.goodFeaturesToTrack(gray, count, .012, 7, mask=interior, blockSize=5)
    return np.empty((0, 2), dtype=int) if points is None else points[:, 0, :].astype(int)


def surface_tracks(pixels, start_depth, start_k, first_pose, rotations, centers, extrinsic, k, depths, masks, label):
    """Back-project first-frame pixels, then move the same rigid points in 3D."""
    z = start_depth[pixels[:, 1], pixels[:, 0]] / 100.0
    cam_first = np.column_stack(((pixels-start_k[2:]) / start_k[:2], np.ones(len(z)))) * z[:, None]
    world_first = (cam_first-first_pose[:3, 3]) @ first_pose[:3, :3]
    object_first = (world_first-centers[0]) @ rotations[0]
    world = np.einsum('tij,pj->tpi', rotations, object_first) + centers[:, None, :]
    cam = to_camera(extrinsic[:, None], world)
    uv = project(cam, k[:, None])
    xy = np.rint(uv).astype(int)
    h, w = start_depth.shape
    u = xy[..., 0].clip(0, w-1)
    v = xy[..., 1].clip(0, h-1)
    idx = np.arange(len(depths))[:, None]
    raster = depths[idx, v, u] / 100.0
    visible = ((xy[..., 0] >= 10) & (xy[..., 0] < w-10) & (xy[..., 1] >= 10) & (xy[..., 1] < h-10)
               & (cam[..., 2] > 0) & (masks[idx, v, u] == label) & (raster > 0) & (raster < 655.35)
               & (abs(raster-cam[..., 2]) <= np.maximum(.12, .018*cam[..., 2])))
    return uv, cam[..., 2], world, visible, raster


def pick_anchors(seq, cfg):
    """Choose the first annotated clip meeting visibility, with no fit to errors."""
    fps, n = cfg['fps'], cfg['clip_frames']
    gap = round(cfg['gap_at_s']*fps)
    critical = slice(gap-3, gap+round(max(cfg['gap_durations_s'])*fps)+5)
    tested = 0
    best_static_count = 0
    best_target_fraction = 0.0
    for start in range(seq.ids[0], seq.ids[-1]-n+2, cfg['search_stride']):
        frames = np.arange(start, start+n)
        if not set(frames).issubset(seq.ids):
            continue
        vehicles = {track for frame, track in seq.poses if frame == start}
        candidates = []
        for track in sorted(vehicles):
            boxes = [seq.boxes.get((f, track)) for f in frames]
            if all(b and int(b['number_pixels']) >= cfg['min_vehicle_pixels'] for b in boxes):
                poses = [seq.poses[f, track] for f in frames]
                centers = np.array([vector(p, [f'world_space_{a}' for a in 'XYZ']) for p in poses])
                speeds = np.linalg.norm(np.diff(centers, axis=0), axis=1)*fps
                before_gap = round(cfg['gap_at_s']*fps)-1
                if min(np.median(speeds), np.median(speeds[:before_gap])) >= cfg['min_speed_m_s']:
                    candidates.append((track, poses, centers))
        if not candidates:
            continue
        tested += 1
        gray = cv2.cvtColor(seq.rgb(start), cv2.COLOR_BGR2GRAY)
        depths = np.array([seq.depth(f) for f in frames]); masks = np.array([seq.mask(f) for f in frames])
        e = np.array([seq.extrinsic[f] for f in frames]); k = np.array([seq.k[f] for f in frames])
        rotations = e[:, :3, :3]
        identity = np.broadcast_to(np.eye(3), rotations.shape)
        stationary = np.zeros((n, 3))
        bg_mask = (masks[0] == 0) & (depths[0] > 500) & (depths[0] < 20000)
        bg_pixels = corners(gray, bg_mask, 700)
        bg_uv, bg_z, _, bg_visible, bg_raster = surface_tracks(bg_pixels, depths[0], k[0], e[0], identity, stationary, e, k, depths, masks, 0)
        usable = np.flatnonzero(bg_visible[0] & bg_visible[critical].all(axis=0)
                               & (bg_visible.mean(axis=0) >= cfg['min_support_visibility']))
        best_static_count = max(best_static_count, len(usable))
        if not len(usable):
            continue
        # Prioritize sustained visibility. The remaining points are shown
        # for context and need not qualify as primary supports.
        primary = max(usable, key=lambda j: bg_visible[:,j].sum())
        extra = [j for j in np.flatnonzero(bg_visible[0] & (bg_visible.mean(axis=0)>=.60)) if j != primary]
        support = [primary,*extra[:cfg['background_points']-1]]
        for track, poses, centers in candidates:
            q = np.array([orientation(row, 'world') for row in poses])
            q_cam = np.array([orientation(row, 'camera') for row in poses])
            centers_cam = np.array([vector(p, [f'camera_space_{a}' for a in 'XYZ']) for p in poses])
            center_err = np.max(np.linalg.norm(to_camera(e, centers)-centers_cam, axis=1))
            rotation_err = np.max(np.linalg.norm(rotations@q-q_cam, axis=(1,2)))
            if center_err > .005 or np.max(abs(rotations@rotations.transpose(0,2,1)-np.eye(3))) > 1e-4:
                raise ValueError(f'Extrinsic convention check failed for {seq.id} track {track}: {center_err=}')
            # Published object Euler angles in world and camera frames need
            # not agree exactly. Report their discrepancy and validate the
            # projected surface track against independent raster depth + ID.
            target_pixels = corners(gray, masks[0] == track+1, 90)
            uv, z, world, visible, raster = surface_tracks(target_pixels, depths[0], k[0], e[0], q, centers, e, k, depths, masks, track+1)
            best_target_fraction = max(best_target_fraction, float(np.max(visible.mean(axis=0), initial=0)))
            h, w = gray.shape
            margin = np.min(np.minimum(uv, [w-1,h-1]-uv), axis=(0,2))
            usable = np.flatnonzero(visible[0] & visible[critical].all(axis=0)
                                      & (visible.mean(axis=0) >= cfg['min_target_visibility'])
                                      & (margin >= cfg['min_target_border_px']))
            if not len(usable):
                continue
            point = max(usable,key=lambda j:(visible[:,j].sum(),margin[j]))
            world = world[:, point]
            if start-1 in seq.extrinsic and (start-1, track) in seq.poses:
                p = seq.poses[start-1, track]
                local = q[0].T@(world[0]-centers[0])
                previous_world = orientation(p, 'world')@local + vector(p, [f'world_space_{a}' for a in 'XYZ'])
                previous_rotation = seq.extrinsic[start-1][:3, :3]
            else:
                previous_world, previous_rotation = world[0], rotations[0]
            velocity_w = np.diff(np.vstack((previous_world, world)), axis=0)*fps
            target_speed = -np.einsum('tij,tj->ti', rotations, velocity_w)
            previous = np.concatenate((previous_rotation[None], rotations[:-1]))
            omega = np.array([cv2.Rodrigues(r @ r_prev.T)[0].ravel()*fps for r, r_prev in zip(rotations, previous)])
            camera_world = -np.einsum('tji,tj->ti', rotations, e[:, :3, 3])
            camera_velocity = np.gradient(camera_world, 1/fps, axis=0)
            # Compare Z of this geometric surface point against the separate
            # raster, which also confirms identity and rejects occlusion.
            checks = dict(center_error_m=float(center_err), rotation_error_fro=float(rotation_err),
                          orthogonality_max=float(np.max(np.abs(rotations @ rotations.transpose(0,2,1)-np.eye(3)))),
                          target_raster_mae_m=float(np.mean(abs(raster[visible[:, point], point]-z[visible[:, point], point]))),
                          static_raster_mae_m=float(np.mean(abs(bg_raster[bg_visible[:,primary],primary]-bg_z[bg_visible[:,primary],primary]))),
                          annotated_support_frames=int(bg_visible[:,primary].sum()),
                          median_target_speed_m_s=float(np.median(np.linalg.norm(velocity_w, axis=1))),
                          windows_examined=tested, initial_velocity='backward' if start>0 else 'zero at first source frame')
            return Anchors(frames, track, np.concatenate((uv[:, point, None], bg_uv[:, support]), axis=1),
                           np.column_stack((z[:, point], bg_z[:, support])), raster[:,point], visible[:, point], bg_visible[:,support],
                           world, camera_velocity, target_speed, omega, k, checks)
    raise RuntimeError(f'No continuously visible reference track in {seq.id}. Candidate windows: {tested}, '
                       f'best static points: {best_static_count}, best target visibility: {best_target_fraction:.1%}. '
                       'Extract more frames or inspect clip selection settings.')
