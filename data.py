#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# Cameras and scenes. Every camera carries a normalized time in [0, 1]. The dataset is
# detected from the files in the source folder:
#   D-NeRF     transforms_train.json   test on transforms_<eval_split>.json
#   HyperNeRF  dataset.json            vrig: left camera trains, right camera tests
#   N3DV       poses_bounds.npy        cam00 tests, all other cameras train
# The HyperNeRF and N3DV readers follow 4DGaussians, HyperNeRF and HexPlane.
#

import json
import os
import random
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from utils import PILtoTorch, SH2RGB, focal2fov, fov2focal, getProjectionMatrix, getWorld2View2


class CameraInfo(NamedTuple):
    R: np.ndarray           # world-to-camera rotation, transposed
    T: np.ndarray           # world-to-camera translation
    FovY: float
    FovX: float
    image: Image.Image      # None: read lazily from image_path, or render-only
    image_path: str
    image_name: str
    width: int
    height: int
    time: float             # normalized to [0, 1]


class PointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray


class SceneInfo(NamedTuple):
    point_cloud: PointCloud
    train_cameras: list
    test_cameras: list
    video_cameras: list     # novel-view trajectory for videos; may be empty
    extent: float           # scene scale: sets densification thresholds and the position learning rate


class Camera:
    """A pinhole camera at normalized time `time`, with its ground-truth image.

    The image is kept on `data_device`, or, with only an `image_path` (N3DV, whose ~6k
    training frames do not fit in memory), read from disk on every access. Cameras with
    neither only render (novel-view videos).
    """

    def __init__(self, info, width, height, image=None, data_device="cuda"):
        self.FoVx, self.FoVy = info.FovX, info.FovY
        self.time, self.image_name, self.image_path = info.time, info.image_name, info.image_path
        self.image_width, self.image_height = width, height
        self.image = image.clamp(0.0, 1.0).to(data_device) if image is not None else None

        self.world_view_transform = torch.tensor(getWorld2View2(info.R, info.T)).transpose(0, 1).cuda()
        projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=self.FoVx, fovY=self.FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    def get_image(self):
        """Ground-truth image (3, H, W) on the GPU, or None for render-only cameras."""
        if self.image is not None:
            return self.image.cuda()
        if self.image_path is None:
            return None
        image = Image.open(self.image_path).resize((self.image_width, self.image_height), Image.LANCZOS)
        return PILtoTorch(image, None)[:3].clamp(0.0, 1.0).cuda()


def load_camera(info, args):
    """A Camera for `info` at the resolution of `args.resolution` (1/2/4/8: downscale by that
    factor; -1: at most 1600 pixels wide; otherwise: that width)."""
    if info.image is None:
        s = args.resolution if args.resolution in [1, 2, 4, 8] else 1
        return Camera(info, round(info.width / s), round(info.height / s))
    w, h = info.image.size
    if args.resolution in [1, 2, 4, 8]:
        size = round(w / args.resolution), round(h / args.resolution)
    else:
        scale = float(max(w / 1600, 1) if args.resolution == -1 else w / args.resolution)
        size = int(w / scale), int(h / scale)
    image = PILtoTorch(info.image, size)
    if image.shape[0] == 4:
        image = image[:3].clamp(0.0, 1.0) * image[3:4]
    return Camera(info, image.shape[2], image.shape[1], image[:3], args.data_device)


class Scene:
    """The cameras of `args.source_path`, and the Gaussians: initialized from the scene's
    points, or loaded from `args.model_path` at `load_iteration` (-1: the last saved)."""

    def __init__(self, args, gaussians, load_iteration=None, shuffle=True):
        self.model_path = args.model_path
        self.gaussians = gaussians
        self.loaded_iter = load_iteration
        if load_iteration == -1:
            self.loaded_iter = max(int(d.split("_")[-1]) for d in os.listdir(os.path.join(self.model_path, "point_cloud")))

        info = read_scene(args)
        if shuffle:
            random.shuffle(info.train_cameras)
            random.shuffle(info.test_cameras)
        self.cameras_extent = info.extent
        self.train_cameras = [load_camera(c, args) for c in info.train_cameras]
        self.test_cameras = [load_camera(c, args) for c in info.test_cameras]
        self.video_cameras = [load_camera(c, args) for c in info.video_cameras]

        if self.loaded_iter:
            print(f"Loading trained model at iteration {self.loaded_iter}")
            gaussians.load_ply(os.path.join(self.model_path, "point_cloud", f"iteration_{self.loaded_iter}", "point_cloud.ply"))
        else:
            gaussians.create_from_pcd(info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        self.gaussians.save_ply(os.path.join(self.model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))


def read_scene(args):
    path = args.source_path
    if os.path.exists(os.path.join(path, "transforms_train.json")):
        print("Found transforms_train.json, assuming a D-NeRF scene.")
        return read_dnerf(path, args.white_background, args.eval_split, args.num_init_points or 100_000)
    if os.path.exists(os.path.join(path, "dataset.json")):
        print("Found dataset.json, assuming a HyperNeRF scene.")
        return read_hypernerf(path)
    if os.path.exists(os.path.join(path, "poses_bounds.npy")):
        print("Found poses_bounds.npy, assuming an N3DV scene.")
        return read_n3dv(path, args.num_init_points or 2_000)
    raise ValueError(f"Could not recognize the scene type of {path}")


def camera_extent(cam_infos):
    """1.1 times the largest distance of a camera center from their mean."""
    centers = np.hstack([np.linalg.inv(getWorld2View2(c.R, c.T))[:3, 3:4] for c in cam_infos])
    dist = np.linalg.norm(centers - np.mean(centers, axis=1, keepdims=True), axis=0, keepdims=True)
    return np.max(dist) * 1.1


def random_colors(num_pts):
    """Near-black random colors for initial Gaussians."""
    return SH2RGB(np.random.random((num_pts, 3)) / 255.0)


def random_point_cloud(num_pts, extent):
    """Uniform random means in the box [-extent, extent]^3."""
    xyz = np.random.random((num_pts, 3)) * 2 * extent - extent
    return PointCloud(xyz, random_colors(num_pts))


# ----------------------------------------------------------------------------- D-NeRF

def read_dnerf_cameras(path, transforms_file, white_background):
    with open(os.path.join(path, transforms_file)) as f:
        contents = json.load(f)
    fovx = contents["camera_angle_x"]
    bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
    cam_infos = []
    for frame in contents["frames"]:
        image_path = os.path.join(path, frame["file_path"] + ".png")
        # camera-to-world in OpenGL/Blender axes (Y up, Z back) -> world-to-camera in COLMAP axes (Y down, Z forward)
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)

        rgba = np.array(Image.open(image_path).convert("RGBA")) / 255.0
        rgb = rgba[:, :, :3] * rgba[:, :, 3:4] + bg * (1 - rgba[:, :, 3:4])
        image = Image.fromarray(np.array(rgb * 255.0, dtype=np.uint8), "RGB")
        cam_infos.append(CameraInfo(R=np.transpose(w2c[:3, :3]), T=w2c[:3, 3],
                                    FovY=focal2fov(fov2focal(fovx, image.size[0]), image.size[1]), FovX=fovx,
                                    image=image, image_path=image_path, image_name=Path(image_path).stem,
                                    width=image.size[0], height=image.size[1], time=float(frame["time"])))
    return cam_infos


def dnerf_orbit(path, transforms_file, num_frames=160, elevation=-30.0, radius=4.0):
    """A 360-degree orbit around the scene that sweeps time from 0 to 1 (for videos)."""
    with open(os.path.join(path, transforms_file)) as f:
        contents = json.load(f)
    fovx = contents["camera_angle_x"]
    width, height = Image.open(os.path.join(path, contents["frames"][0]["file_path"] + ".png")).size
    fovy = focal2fov(fov2focal(fovx, width), height)

    def rot_x(a):
        return np.array([[1, 0, 0, 0], [0, np.cos(a), -np.sin(a), 0], [0, np.sin(a), np.cos(a), 0], [0, 0, 0, 1]])

    def rot_y(a):
        return np.array([[np.cos(a), 0, -np.sin(a), 0], [0, 1, 0, 0], [np.sin(a), 0, np.cos(a), 0], [0, 0, 0, 1]])

    cam_infos = []
    angles = np.linspace(-180, 180, num_frames + 1)[:-1]
    for idx, (angle, time) in enumerate(zip(angles, np.linspace(0, 1, num_frames))):
        c2w = np.eye(4)
        c2w[2, 3] = radius
        c2w = rot_y(angle / 180. * np.pi) @ (rot_x(elevation / 180. * np.pi) @ c2w)
        c2w = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]) @ c2w
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        cam_infos.append(CameraInfo(R=np.transpose(w2c[:3, :3]), T=w2c[:3, 3], FovY=fovy, FovX=fovx,
                                    image=None, image_path=None, image_name=f"{idx:05d}",
                                    width=width, height=height, time=float(time)))
    return cam_infos


def read_dnerf(path, white_background, eval_split, num_init_points, init_extent=1.3):
    train = read_dnerf_cameras(path, "transforms_train.json", white_background)
    test = read_dnerf_cameras(path, f"transforms_{eval_split}.json", white_background)
    print("Train cameras:", len(train), "Test cameras:", len(test))
    video = dnerf_orbit(path, "transforms_train.json")
    # D-NeRF has no SfM points: start from random means inside the bounds of the scene.
    return SceneInfo(random_point_cloud(num_init_points, init_extent), train, test, video, camera_extent(train))


# ----------------------------------------------------------------------------- HyperNeRF

def read_hypernerf(path, ratio=0.5):
    """Expects the official release: dataset.json, metadata.json, scene.json, points.npy,
    camera/<id>.json and rgb/2x/<id>.png."""
    def load(name):
        with open(os.path.join(path, name)) as f:
            return json.load(f)

    scene, meta, dataset = load("scene.json"), load("metadata.json"), load("dataset.json")
    coord_scale, center = scene["scale"], np.asarray(scene["center"], np.float32)
    ids = dataset["ids"]
    if dataset["val_ids"]:
        train_ids, val_ids = set(dataset["train_ids"]), set(dataset["val_ids"])
        i_train = [i for i, id_ in enumerate(ids) if id_ in train_ids]
        i_test = [i for i, id_ in enumerate(ids) if id_ in val_ids]
    else:  # interp scenes: every 4th frame trains, the frame two after it tests
        i_train = list(range(0, len(ids), 4))
        i_test = [i + 2 for i in i_train][:-1]
    warp_ids = [meta[id_]["warp_id"] for id_ in ids]

    def cam_info(idx):
        cam = load(os.path.join("camera", f"{ids[idx]}.json"))
        position = (np.asarray(cam["position"], np.float32) - center) * coord_scale
        R = np.asarray(cam["orientation"], np.float32).T
        focal = np.float32(cam["focal_length"]) * ratio
        image_path = os.path.join(path, "rgb", f"{int(1 / ratio)}x", f"{ids[idx]}.png")
        image = Image.open(image_path)
        width, height = image.size
        return CameraInfo(R=R, T=-position @ R, FovY=focal2fov(focal, height), FovX=focal2fov(focal, width),
                          image=image, image_path=image_path, image_name=os.path.basename(image_path),
                          width=width, height=height, time=warp_ids[idx] / max(warp_ids))

    train, test = [cam_info(i) for i in i_train], [cam_info(i) for i in i_test]
    print("Train cameras:", len(train), "Test cameras:", len(test))
    xyz = np.load(os.path.join(path, "points.npy"), allow_pickle=True).astype(np.float32)
    xyz = ((xyz - center) * coord_scale).astype(np.float32)
    return SceneInfo(PointCloud(xyz, random_colors(xyz.shape[0])), train, test, [], camera_extent(train))


# ----------------------------------------------------------------------------- N3DV

def normalize(v):
    return v / np.linalg.norm(v)


def center_poses(poses):
    """Expresses `poses` (N, 3, 4) relative to their average pose."""
    z = normalize(poses[..., 2].mean(0))
    x = normalize(np.cross(z, poses[..., 1].mean(0)))
    pose_avg = np.eye(4)
    pose_avg[:3] = np.stack([x, np.cross(x, z), z, poses[..., 3].mean(0)], 1)
    last_row = np.tile(np.array([0, 0, 0, 1]), (len(poses), 1, 1))
    return (np.linalg.inv(pose_avg) @ np.concatenate([poses, last_row], 1))[:, :3]


def read_n3dv(path, num_init_points, init_extent=6.0, downsample=2, num_frames=300):
    """Expects poses_bounds.npy and the frames extracted by scripts/prepare_n3dv.py
    (camXX/images/0000.png ...), at half the original resolution."""
    poses_arr = np.load(os.path.join(path, "poses_bounds.npy"))
    poses = poses_arr[:, :-2].reshape([-1, 3, 5])
    near_fars = poses_arr[:, -2:]
    cam_dirs = sorted(d for d in os.listdir(path)
                      if re.fullmatch(r"cam\d+", d) and os.path.isdir(os.path.join(path, d, "images")))
    assert len(cam_dirs) == poses_arr.shape[0], \
        f"{len(cam_dirs)} camera folders with images/ but {poses_arr.shape[0]} poses; run scripts/prepare_n3dv.py"

    H, W, focal = poses[0, :, -1]
    H, W, focal = int(H) // downsample, int(W) // downsample, focal / downsample
    # LLFF stores (down, right, back); convert to (right, up, back), center the rig and
    # rescale so that the nearest plane sits at z = 4/3.
    poses = np.concatenate([poses[..., 1:2], -poses[..., :1], poses[..., 2:4]], -1)
    poses = center_poses(poses)
    poses[..., 3] /= near_fars.min() * 0.75

    train, test = [], []
    for index, cam_dir in enumerate(cam_dirs):
        images_dir = os.path.join(path, cam_dir, "images")
        R = -poses[index][:3, :3]
        R[:, 0] = -R[:, 0]
        T = -poses[index][:3, 3].dot(R)
        for idx, name in enumerate(sorted(os.listdir(images_dir))[:num_frames]):
            info = CameraInfo(R=R, T=T, FovY=focal2fov(focal, H), FovX=focal2fov(focal, W),
                              image=None, image_path=os.path.join(images_dir, name),
                              image_name=f"{cam_dir}_{name}", width=W, height=H, time=idx / (num_frames - 1))
            (test if index == 0 else train).append(info)
    print("Train cameras:", len(train), "Test cameras:", len(test))
    # N3DV starts from random means around the scene center.
    return SceneInfo(random_point_cloud(num_init_points, init_extent), train, test, [], camera_extent(train))
