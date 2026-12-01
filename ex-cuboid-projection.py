from argparse import ArgumentParser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations, permutations, product
import json
from pathlib import Path
from runpy import run_path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


IMAGE_SIZE = (640, 480)
MIN_DETECTED_CORNERS = 4
RECONSTRUCTION_TOLERANCE_M = 1e-6
VERTICAL_FOV = 50.0
CAMERA_POSITION_CENTER = np.array([0.0, 0.0, 1.3])
CAMERA_DIRECTION = np.array([0.0, 0.0, -1.0])
CORNER_SIDES = np.array(list(product((0, 1), repeat=3)))
FACES = [
    np.flatnonzero(CORNER_SIDES[:, axis] == side)[[0, 1, 3, 2]]
    for axis, side in product(range(3), (0, 1))
]

EDGES = [
    (a, b) for a, b in combinations(range(8), 2)
    if np.count_nonzero(CORNER_SIDES[a] != CORNER_SIDES[b]) == 1
]


class SimulationScene(NamedTuple):
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    intrinsics: np.ndarray
    object_rotation: np.ndarray
    object_center: np.ndarray
    lengths: np.ndarray
    vertices: np.ndarray
    model_radius: float
    image_size: tuple[int, int]


class ObservationInputs(NamedTuple):
    intrinsics: np.ndarray
    detected_pixels: np.ndarray
    normalized_cloud: np.ndarray
    ground_plane: np.ndarray | None = None
    known_height: float | None = None
    minimum_z_depth: float | None = None
    image_size: tuple[int, int] = IMAGE_SIZE


class ImageProjection(NamedTuple):
    pixels: np.ndarray
    visible_vertices: np.ndarray
    visible_edges: list[tuple[int, int]]


class DetectionSample(NamedTuple):
    picked: np.ndarray
    error: str | None = None


class SimulatedCapture(NamedTuple):
    reference: ImageProjection
    observations: ObservationInputs | None
    error: str | None = None


class TranslationSearch(NamedTuple):
    translation: np.ndarray
    matched_indices: np.ndarray
    total_distance: float
    anchors: np.ndarray
    hypotheses: list[np.ndarray]
    hypothesis_scores: list[float]
    best_index: int
    model_points: np.ndarray


class ScaleEstimate(NamedTuple):
    label: str
    scale: float | None
    status: str = ""
    translation_m: np.ndarray | None = None
    model_points_m: np.ndarray | None = None


class ReconstructionEstimate(NamedTuple):
    search: TranslationSearch
    used_pixels: np.ndarray
    planes: np.ndarray
    inlier_counts: list[int]
    scales: tuple[ScaleEstimate, ...]
    bottom_pixels: np.ndarray | None
    ground_points: np.ndarray | None


# Shared camera geometry


def in_image(pixels, image_size=IMAGE_SIZE):
    width, height = image_size
    return (
        (pixels[:, 0] >= -0.5) & (pixels[:, 0] <= width - 0.5)
        & (pixels[:, 1] >= -0.5) & (pixels[:, 1] <= height - 0.5)
    )


def project_camera_points(camera_points, intrinsics):
    homogeneous = camera_points @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def minimum_image_depth(camera_points, intrinsics, image_size=IMAGE_SIZE):
    """Return the minimum camera Z over the cuboid surface inside the image."""
    width, height = image_size
    u, v, z = intrinsics
    frustum_planes = (
        z, u + 0.5 * z, (width - 0.5) * z - u,
        v + 0.5 * z, (height - 0.5) * z - v,
    )
    depths = []
    for face in FACES:
        polygon = list(camera_points[face])
        for plane in frustum_planes:
            if not polygon:
                break
            clipped = []
            previous = polygon[-1]
            previous_side = previous @ plane
            for point in polygon:
                side = point @ plane
                if (side >= 0) != (previous_side >= 0):
                    fraction = previous_side / (previous_side - side)
                    clipped.append(previous + fraction * (point - previous))
                if side >= 0:
                    clipped.append(point)
                previous, previous_side = point, side
            polygon = clipped
        depths.extend(point[2] for point in polygon)
    return min(depths, default=None)


def visible_cuboid_features(camera_points):
    """Find front-facing faces from their outward normals in camera coordinates."""
    center = camera_points.mean(axis=0)
    visible_vertices = np.zeros(len(camera_points), dtype=bool)
    visible_edges = set()
    for face in FACES:
        a, b, c, _ = camera_points[face]
        outward = np.cross(b - a, c - a)
        if outward @ (a - center) < 0:
            outward = -outward
        if outward @ -a <= 0:
            continue
        visible_vertices[face] = True
        visible_edges.update(
            tuple(sorted((i, j))) for i, j in zip(face, np.roll(face, -1))
        )
    return visible_vertices, sorted(visible_edges)


def project_cuboid(vertices, camera_position, camera_rotation, intrinsics):
    """Project a world-space cuboid and compute its camera visibility."""
    camera_points = (vertices - camera_position) @ camera_rotation.T
    return ImageProjection(
        project_camera_points(camera_points, intrinsics),
        *visible_cuboid_features(camera_points),
    )


@lru_cache(maxsize=1)
def cuboid_fitting_functions():
    return run_path(str(Path(__file__).with_name("ex-cuboid-fitting.py")))


# 1. Simulation conditions


def moving_cuboid(elapsed, phase):
    """Return a smoothly moving, scaling cuboid with its bottom on world z=0."""
    lengths = np.array([0.26, 0.30, 0.24]) + np.array([0.10, 0.09, 0.08]) * np.sin(
        2 * np.pi * elapsed / np.array([36.0, 44.0, 52.0]) + phase[:3]
    )
    xy = np.array([0.23, 0.19]) * np.sin(
        2 * np.pi * elapsed / np.array([40.0, 54.0]) + phase[3:5]
    )
    yaw = 2 * np.pi * elapsed / 80.0 + phase[5]
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    vertices = (CORNER_SIDES - 0.5) * lengths
    center = np.r_[xy, lengths[2] / 2]
    return vertices, rotation, lengths, center


def camera_matrices(direction=CAMERA_DIRECTION):
    """Return K and world-to-camera rotation for X right, Y down, Z forward."""
    width, height = IMAGE_SIZE
    f = (height / 2) / np.tan(np.radians(VERTICAL_FOV / 2))
    intrinsics = np.array([
        [f, 0, (width - 1) / 2],
        [0, f, (height - 1) / 2],
        [0, 0, 1],
    ])
    forward = direction / np.linalg.norm(direction)
    world_up = [0.0, 1.0, 0.0] if np.isclose(abs(forward[2]), 1.0) else [0.0, 0.0, 1.0]
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return intrinsics, np.stack((right, down, forward))


def create_simulation_scene(elapsed, phase, camera_position, *, camera_direction=CAMERA_DIRECTION):
    """Set the camera and cuboid poses before generating any observations."""
    local_vertices, object_rotation, lengths, center = moving_cuboid(elapsed, phase)
    intrinsics, camera_rotation = camera_matrices(camera_direction)
    return SimulationScene(
        camera_position=camera_position,
        camera_rotation=camera_rotation,
        intrinsics=intrinsics,
        object_rotation=object_rotation,
        object_center=center,
        lengths=lengths,
        vertices=local_vertices @ object_rotation.T + center,
        model_radius=float(np.linalg.norm(local_vertices, axis=1).max()),
        image_size=IMAGE_SIZE,
    )


# 2. Simulated sensor and DNN inputs


def make_detected_points(pixels, visible_vertices, image_size=IMAGE_SIZE):
    """Use all visible cuboid corners that project into the image."""
    visible_pixels = pixels[visible_vertices & in_image(pixels, image_size)]
    count = len(visible_pixels)
    if count < MIN_DETECTED_CORNERS:
        error = f"2D 검출 실패: 남은 꼭짓점이 {count}개입니다. 최소 {MIN_DETECTED_CORNERS}개가 필요합니다."
        return DetectionSample(visible_pixels[:0], error)
    return DetectionSample(visible_pixels)


def simulate_observations(scene, rng, *, use_depth):
    """Return synthetic solver inputs and a separate reference image for diagnostics."""
    camera_points = (scene.vertices - scene.camera_position) @ scene.camera_rotation.T
    reference = ImageProjection(
        project_camera_points(camera_points, scene.intrinsics),
        *visible_cuboid_features(camera_points),
    )
    sample = make_detected_points(reference.pixels, reference.visible_vertices, scene.image_size)
    if sample.error:
        return SimulatedCapture(reference, None, sample.error)

    sample_surface = cuboid_fitting_functions()["sample_cuboid_surface"]
    local_cloud = sample_surface(scene.lengths / scene.model_radius, rng)
    model_to_camera = scene.camera_rotation @ scene.object_rotation
    # World z=0 expressed in camera coordinates: n·X + d = 0.
    ground_plane = np.r_[scene.camera_rotation[:, 2], scene.camera_position[2]]
    depth = minimum_image_depth(camera_points, scene.intrinsics, scene.image_size) if use_depth else None
    observations = ObservationInputs(
        intrinsics=scene.intrinsics,
        detected_pixels=sample.picked,
        normalized_cloud=local_cloud @ model_to_camera.T,
        ground_plane=ground_plane,
        known_height=float(scene.lengths[2]),
        minimum_z_depth=depth,
        image_size=scene.image_size,
    )
    return SimulatedCapture(reference, observations)


# 3. Reconstruction from observations


def estimate_translation(points_3d, pixels, intrinsics, rotation):
    """Estimate t in X_camera = R @ X_model + t from matched image points."""
    points_3d = np.asarray(points_3d, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or points_3d.shape != (len(pixels), 3):
        raise ValueError("Expected matched (N, 3) model points and (N, 2) pixels")

    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    rays = np.linalg.solve(intrinsics, homogeneous.T).T
    x, y = (rays[:, :2] / rays[:, 2, None]).T
    X, Y, Z = (points_3d @ rotation.T).T

    A = np.zeros((2 * len(pixels), 3))
    A[0::2, 0] = 1
    A[1::2, 1] = 1
    A[0::2, 2] = -x
    A[1::2, 2] = -y
    b = np.column_stack((x * Z - X, y * Z - Y)).ravel()
    if len(pixels) < 2 or np.linalg.matrix_rank(A) < 3:
        raise ValueError("Translation is underdetermined by these correspondences")
    return np.linalg.pinv(A) @ b


@lru_cache(maxsize=None)
def assignment_indices(candidate_count, detection_count):
    """Enumerate one-to-one assignments for the at-most-eight cuboid corners."""
    return np.array(list(permutations(range(candidate_count), detection_count)))


def estimate_unmatched_translation(
    points_3d, detected_points_2d, intrinsics, image_size=IMAGE_SIZE,
):
    """Estimate normalized t from camera-aligned cuboid corners in FACES order."""
    points_3d = np.asarray(points_3d, dtype=float)
    detected_points_2d = np.asarray(detected_points_2d, dtype=float)
    if points_3d.shape != (8, 3):
        raise ValueError("Expected all eight normalized cuboid corners in topology order")
    if (detected_points_2d.ndim != 2 or detected_points_2d.shape[1] != 2
            or len(detected_points_2d) < MIN_DETECTED_CORNERS):
        raise ValueError(f"At least {MIN_DETECTED_CORNERS} detected image points are required")

    anchor_pair = max(
        combinations(detected_points_2d, 2), key=lambda pair: np.linalg.norm(pair[0] - pair[1]),
    )
    anchors = np.stack(anchor_pair)
    if np.array_equal(anchors[0], anchors[1]):
        raise ValueError("The detected image points must include distinct pixels")

    detection_rows = np.arange(len(detected_points_2d))
    identity = np.eye(3)
    hypotheses = []
    hypothesis_scores = []
    best_index = None
    best_indices = None
    best_distance = np.inf
    for model_pair in permutations(range(len(points_3d)), 2):
        translation = estimate_translation(
            points_3d[list(model_pair)], anchors, intrinsics, identity,
        )
        camera_points = points_3d + translation
        if np.any(camera_points[:, 2] <= 0):
            continue

        reprojected = project_camera_points(camera_points, intrinsics)
        visible, _ = visible_cuboid_features(camera_points)
        usable = visible & in_image(reprojected, image_size)
        if not usable[list(model_pair)].all():
            continue
        visible_indices = np.flatnonzero(usable)
        if len(visible_indices) < len(detected_points_2d):
            continue

        distances = np.linalg.norm(
            detected_points_2d[:, None, :] - reprojected[None, visible_indices, :],
            axis=2,
        )
        assignments = assignment_indices(len(visible_indices), len(detected_points_2d))
        totals = distances[detection_rows, assignments].sum(axis=1)
        best_assignment = totals.argmin()
        total_distance = totals[best_assignment]
        hypotheses.append(translation)
        hypothesis_scores.append(total_distance)
        if total_distance < best_distance:
            best_index = len(hypotheses) - 1
            best_indices = visible_indices[assignments[best_assignment]]
            best_distance = total_distance

    if best_index is None:
        raise ValueError("No translation hypothesis has visible in-frame anchors and enough matching corners")
    return TranslationSearch(
        hypotheses[best_index], best_indices, best_distance, anchors,
        hypotheses, hypothesis_scores, best_index, points_3d,
    )


def estimate_scale_from_ground_plane(camera_points, intrinsics, plane):
    """Return scale, projected bottom pixels, and their metric ray-plane intersections."""
    plane = np.asarray(plane, dtype=float)
    normal_length = np.linalg.norm(plane[:3])
    if plane.shape != (4,) or not np.isfinite(plane).all() or normal_length == 0:
        raise ValueError("바닥 평면의 법선이 유효하지 않습니다.")
    normal, offset = plane[:3] / normal_length, plane[3] / normal_length
    if abs(offset) <= 1e-12:
        raise ValueError("바닥 평면이 카메라 중심을 지나 스케일을 구할 수 없습니다.")
    # The camera and the cuboid are on the same side of the supporting plane.
    if offset < 0:
        normal, offset = -normal, -offset

    bottom_face = min(FACES, key=lambda face: camera_points[face].mean(axis=0) @ normal)
    bottom_points = camera_points[bottom_face]
    bottom_points = bottom_points[bottom_points[:, 2] > 0]
    if len(bottom_points) == 0:
        raise ValueError("카메라 앞에 있는 밑면 꼭짓점이 없습니다.")
    # Model projections provide rays even for occluded or off-image corners.
    pixels = project_camera_points(bottom_points, intrinsics)

    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    rays = np.linalg.solve(intrinsics, homogeneous.T).T
    denominator = rays @ normal
    # With a positive plane offset, only rays pointing into the plane intersect in front.
    valid = denominator < -1e-12
    if not valid.any():
        raise ValueError("밑면 꼭짓점의 광선이 카메라 앞에서 바닥과 교차하지 않습니다.")
    intersections = rays[valid] * (-offset / denominator[valid, None])
    scales = intersections[:, 2] / bottom_points[valid, 2]
    return float(np.median(scales)), pixels[valid], intersections


def estimate_scale_from_known_height(model_points, ground_plane, known_height):
    """Recover metric scale from the extent along the ground plane normal."""
    normal = np.asarray(ground_plane, dtype=float)[:3]
    normal_length = np.linalg.norm(normal)
    if not np.isfinite(normal_length) or normal_length <= 0:
        raise ValueError("바닥 평면의 법선이 유효하지 않습니다.")
    if not np.isfinite(known_height) or known_height <= 0:
        raise ValueError("실제 높이는 양수여야 합니다.")

    normalized_height = float(np.ptp(model_points @ (normal / normal_length)))
    if not np.isfinite(normalized_height) or normalized_height <= 0:
        raise ValueError("정규화 직육면체의 높이가 유효하지 않습니다.")
    return known_height / normalized_height, normalized_height


def solve_observations(observations, rng, *, fit_threshold=0.001):
    """Fit geometry and estimate motion and scale using only available observations."""
    used_pixels = observations.detected_pixels
    if len(used_pixels) < MIN_DETECTED_CORNERS:
        raise ValueError(f"2D 검출 실패: 최소 {MIN_DETECTED_CORNERS}개가 필요합니다.")
    fit_cuboid = cuboid_fitting_functions()["fit_normalized_cuboid"]
    planes, inliers, corners = fit_cuboid(
        observations.normalized_cloud, rng, threshold=fit_threshold,
    )
    search = estimate_unmatched_translation(
        corners, used_pixels, observations.intrinsics, observations.image_size,
    )
    camera_points = search.model_points + search.translation

    depth = ScaleEstimate("Z 깊이", None, "깊이 Z 입력 없음")
    if observations.minimum_z_depth is not None:
        measured_z = observations.minimum_z_depth
        normalized_z = minimum_image_depth(camera_points, observations.intrinsics, observations.image_size)
        if not np.isfinite(measured_z) or measured_z <= 0 or normalized_z is None or normalized_z <= 0:
            depth = ScaleEstimate("Z 깊이", None, "유효한 정규화 Z 깊이 없음")
        else:
            depth = ScaleEstimate("Z 깊이", measured_z / normalized_z)

    plane = ScaleEstimate("바닥 평면", None, "바닥 평면 입력 없음")
    height = ScaleEstimate("알려진 높이", None, "바닥 평면 또는 높이 입력 없음")
    bottom_pixels = ground_points = None
    if observations.ground_plane is not None:
        try:
            scale, bottom_pixels, ground_points = estimate_scale_from_ground_plane(
                camera_points, observations.intrinsics, observations.ground_plane,
            )
        except ValueError as error:
            plane = ScaleEstimate("바닥 평면", None, str(error))
        else:
            plane = ScaleEstimate("바닥 평면", scale)

        if observations.known_height is not None:
            try:
                scale, _ = estimate_scale_from_known_height(
                    search.model_points, observations.ground_plane, observations.known_height,
                )
            except ValueError as error:
                height = ScaleEstimate("알려진 높이", None, str(error))
            else:
                height = ScaleEstimate("알려진 높이", scale)

    scales = tuple(
        method._replace(
            translation_m=method.scale * search.translation,
            model_points_m=method.scale * search.model_points,
        ) if method.scale is not None else method
        for method in (depth, plane, height)
    )
    return ReconstructionEstimate(search, used_pixels, planes, inliers, scales, bottom_pixels, ground_points)


# Diagnostics, rendering, and execution


def add_rgb_axes(fig, *, row, origin, length, labels, directions, negative_length=0.0):
    """Draw an RGB axis triad with positive arrowheads."""
    for label, direction, color in zip(labels, directions, ("red", "green", "blue")):
        tip = origin + length * direction
        arrow = 0.08 * length * direction
        shaft = np.stack((origin - negative_length * direction, tip - arrow))
        fig.add_trace(go.Scatter3d(
            x=shaft[:, 0], y=shaft[:, 1], z=shaft[:, 2],
            mode="lines", line=dict(color=color, width=5),
            showlegend=False, hoverinfo="skip",
        ), row=row, col=1)
        fig.add_trace(go.Cone(
            x=[tip[0]], y=[tip[1]], z=[tip[2]],
            u=[arrow[0]], v=[arrow[1]], w=[arrow[2]],
            anchor="tip", sizemode="raw", sizeref=1,
            colorscale=[[0, color], [1, color]], showscale=False,
            showlegend=False, hoverinfo="skip",
        ), row=row, col=1)
        fig.add_trace(go.Scatter3d(
            x=[tip[0]], y=[tip[1]], z=[tip[2]], text=[label],
            mode="text", textposition="top center", textfont=dict(color=color),
            showlegend=False, hoverinfo="skip",
        ), row=row, col=1)


def add_top_hypothesis_projections(fig, search, intrinsics):
    """Draw the two best hypotheses, with the first-ranked one on top."""
    ranked = sorted(range(len(search.hypotheses)), key=search.hypothesis_scores.__getitem__)[:2]
    for rank, index in reversed(list(enumerate(ranked, start=1))):
        camera_points = search.model_points + search.hypotheses[index]
        projected = project_camera_points(camera_points, intrinsics)
        _, visible_edges = visible_cuboid_features(camera_points)
        visible_edges = set(visible_edges)
        hidden_u, hidden_v = [], []
        visible_u, visible_v = [], []
        for a, b in EDGES:
            u, v = (visible_u, visible_v) if (a, b) in visible_edges else (hidden_u, hidden_v)
            u.extend((projected[a, 0], projected[b, 0], None))
            v.extend((projected[a, 1], projected[b, 1], None))

        color = "#2563eb" if rank == 1 else "#6b7280"
        score = search.hypothesis_scores[index]
        for u, v, width, dash in (
            (hidden_u, hidden_v, 1.5, "dash"),
            (visible_u, visible_v, 3, "solid"),
        ):
            fig.add_trace(go.Scatter(
                x=u, y=v, mode="lines", line=dict(color=color, width=width, dash=dash),
                name=f"{rank}위 · {score:.4g} px", legendgroup=f"hypothesis-{rank}",
                legendrank=1000 + rank, showlegend=(dash == "solid"), hoverinfo="skip",
            ), row=1, col=3)


def add_scene_and_image(
    fig, vertices, pixels, visible_vertices, visible_edges, camera_position, *, row,
):
    center = vertices.mean(axis=0)
    triangles = []
    for face in FACES:
        a, b, c, d = face
        normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        if normal @ (vertices[a] - center) < 0:
            b, d = d, b
        triangles.extend(((a, b, c), (a, c, d)))
    i, j, k = zip(*triangles)
    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], i=i, j=j, k=k,
        color="#92b7e5", flatshading=True, showlegend=False, hoverinfo="skip",
    ), row=row, col=1)
    edge_xyz = [[], [], []]
    for a, b in EDGES:
        for coordinates, start, end in zip(edge_xyz, vertices[a], vertices[b]):
            coordinates.extend((start, end, None))
    fig.add_trace(go.Scatter3d(
        x=edge_xyz[0], y=edge_xyz[1], z=edge_xyz[2], mode="lines",
        line=dict(color="#303b4e", dash="dash", width=4),
        showlegend=False, hoverinfo="skip",
    ), row=row, col=1)
    fig.add_trace(go.Surface(
        x=[-0.85, 0.85], y=[-0.85, 0.85], z=np.zeros((2, 2)),
        colorscale=[[0, "#aab9ca"], [1, "#aab9ca"]],
        opacity=0.17, showscale=False, showlegend=False, hoverinfo="skip",
    ), row=row, col=1)
    add_rgb_axes(
        fig, row=row, origin=np.zeros(3), length=1.5, labels="XYZ",
        directions=np.eye(3), negative_length=1.5,
    )
    _, camera_rotation = camera_matrices()
    camera_start = len(fig.data)
    add_rgb_axes(
        fig, row=row, origin=camera_position, length=0.25,
        labels=("Xc", "Yc", "Zc"), directions=camera_rotation,
    )
    look_line = np.stack((camera_position, camera_position + 1.2 * camera_rotation[2]))
    fig.add_trace(go.Scatter3d(
        x=look_line[:, 0], y=look_line[:, 1], z=look_line[:, 2],
        mode="lines+markers+text",
        text=["카메라", ""], textposition="top center",
        line=dict(color="#07869a", dash="dot"), marker=dict(size=[5, 0]),
        showlegend=False, hoverinfo="skip",
    ), row=row, col=1)

    camera_end = len(fig.data)
    u, v = [], []
    for a, b in visible_edges:
        u.extend((pixels[a, 0], pixels[b, 0], None))
        v.extend((pixels[a, 1], pixels[b, 1], None))
    fig.add_trace(go.Scatter(
        x=u, y=v, mode="lines", line=dict(color="#303b4e", dash="dash", width=2),
        name="보이는 모서리", hoverinfo="skip", showlegend=(row == 1),
    ), row=row, col=2)

    projected = pixels[visible_vertices & in_image(pixels)]
    fig.add_trace(go.Scatter(
        x=projected[:, 0], y=projected[:, 1], mode="markers",
        marker=dict(size=8, color="#87909d"), name="보이는 꼭짓점",
        showlegend=(row == 1),
        hovertemplate="u=%{x:.1f}, v=%{y:.1f} px<extra></extra>",
    ), row=row, col=2)

    return {
        "camera": [
            {
                "index": index,
                "offsets": (
                    np.column_stack((trace.x, trace.y, trace.z)) - camera_position
                ).tolist(),
            }
            for index, trace in enumerate(fig.data[camera_start:camera_end], start=camera_start)
        ],
        "edges": camera_end,
        "vertices": camera_end + 1,
    }


def max_corner_error(original, restored):
    """Calculate the symmetric maximum nearest-corner distance in meters."""
    distances = np.linalg.norm(restored[:, None] - original[None, :], axis=2)
    return float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))


def reconstruction_status(max_error):
    verdict = "일치" if max_error <= RECONSTRUCTION_TOLERANCE_M else "불일치"
    return (
        f"3D 복원 일치 여부: {verdict}",
        f"최대 꼭짓점 오차 {max_error:.3g} m · 기준 {RECONSTRUCTION_TOLERANCE_M:g} m 이하",
    )


def make_figure(
    vertices, pixels, visible_vertices, visible_edges, *,
    camera_position, detected_pixels=None, search=None,
    debug_message=None, reconstruction=None,
):
    width, height = IMAGE_SIZE
    specs = [[{"type": "scene"}, {"type": "xy"}, {"type": "xy"}]]
    titles = ["원본 3D 장면", "원본 카메라 영상", "이동 가설 재투영 · 상위 2개"]
    image_panels = [(1, 2, "x"), (1, 3, "x2")]
    if reconstruction is not None:
        specs.append([{"type": "scene"}, {"type": "xy"}, None])
        verdict, details = reconstruction_status(max_corner_error(vertices, reconstruction[0]))
        titles.extend([f"복원된 3D 장면<br><sup>{verdict} · {details}</sup>", "복원 카메라 영상"])
        image_panels.append((2, 2, "x3"))
    fig = make_subplots(
        rows=len(specs), cols=3, specs=specs,
        subplot_titles=titles, horizontal_spacing=0.055, vertical_spacing=0.12,
    )
    preview_traces = add_scene_and_image(
        fig, vertices, pixels, visible_vertices, visible_edges, camera_position, row=1,
    )
    if reconstruction is not None:
        add_scene_and_image(fig, *reconstruction, row=2)

    intrinsics, camera_rotation = camera_matrices()
    preview_traces["detections"] = None
    if detected_pixels is not None:
        preview_traces["detections"] = len(fig.data)
        fig.add_trace(go.Scatter(
            x=detected_pixels[:, 0], y=detected_pixels[:, 1], mode="markers",
            name="사용한 2D 점" if search is not None else "검출된 2D 점", marker=dict(size=9, color="#dc2626"),
            hovertemplate="u=%{x:.1f}, v=%{y:.1f} px<extra></extra>",
        ), row=1, col=2)
    preview_traces["anchors"] = None
    if search is not None:
        preview_traces["anchors"] = len(fig.data)
        fig.add_trace(go.Scatter(
            x=search.anchors[:, 0], y=search.anchors[:, 1],
            mode="markers+text", text=["1", "2"], textposition="top center",
            name="선택한 기준점",
            marker=dict(symbol="circle-open", size=16, color="#136edd", line=dict(width=3)),
        ), row=1, col=2)
        add_top_hypothesis_projections(fig, search, intrinsics)

    if debug_message:
        fig.add_annotation(
            x=0.5, y=0.5, xref="x2 domain", yref="y2 domain",
            text=debug_message, showarrow=False, align="center",
        )

    for row, col, xref in image_panels:
        fig.update_xaxes(
            title="u (px)", range=[-0.5, width - 0.5], fixedrange=True,
            constrain="domain", showgrid=False, zeroline=False, row=row, col=col,
        )
        fig.update_yaxes(
            title="v (px)", range=[height - 0.5, -0.5], fixedrange=True,
            scaleanchor=xref, constrain="domain", showgrid=False, zeroline=False, row=row, col=col,
        )
    fig.update_layout(
        height=900 if reconstruction is not None else 650, template="plotly_white", legend=dict(orientation="h", y=-0.12),
    )
    fig.update_layout(meta={"cameraPreview": {
        "vertices": vertices.tolist(),
        "faces": [face.tolist() for face in FACES],
        "intrinsics": intrinsics.tolist(),
        "rotation": camera_rotation.tolist(),
        "initial": camera_position.tolist(),
        "imageSize": IMAGE_SIZE,
        "traces": preview_traces,
    }})
    fig.update_scenes(
        aspectmode="data", xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
    )
    return fig


def report_and_render_reconstruction(scene, observations, estimate):
    """Compare the estimated scene to synthetic ground truth for debugging."""
    search = estimate.search
    true_translation = scene.camera_rotation @ (scene.object_center - scene.camera_position)
    print(f"\n[정규화 점군과 RANSAC 피팅] 점 {len(observations.normalized_cloud)}개, 면 {len(estimate.planes)}개")
    for index, (plane, count) in enumerate(zip(estimate.planes, estimate.inlier_counts), 1):
        print(f"면 {index}: {np.round(plane, 6)} · 인라이어 {count}개")
    print("피팅한 정규화 꼭짓점:", np.round(search.model_points, 6))
    print("모의 2D 검출점 (px):", np.round(observations.detected_pixels, 3))
    print(f"매칭에 사용한 2D 점: {len(estimate.used_pixels)}/{len(observations.detected_pixels)}개")
    print(f"3D 점 쌍 가설: 56개 · 평가 가능한 가설: {len(search.hypotheses)}개")
    print("추정 t (정규화 단위):", np.round(search.translation, 9))
    print(f"일대일 매칭 재투영 거리 합: {search.total_distance:.6g} px")
    if estimate.bottom_pixels is not None:
        print("밑면 재투영 좌표 (px):", np.round(estimate.bottom_pixels, 3))
        print("광선과 바닥의 교점 (카메라 좌표, m):", np.round(estimate.ground_points, 6))

    print("\n[스케일 복원 방식 비교]")
    print("실제 t (m):", np.round(true_translation, 9))
    print("방식 | 스케일 (m) | 추정 t (m) | 이동 오차 (m)")
    for method in estimate.scales:
        if method.scale is None:
            print(f"{method.label} | {method.status}")
        else:
            translation = method.translation_m
            error = np.linalg.norm(translation - true_translation)
            print(f"{method.label} | {method.scale:.9f} | {np.round(translation, 9)} | {error:.3e}")

    selected = next((method for method in estimate.scales if method.scale is not None), None)
    if selected is None:
        return None

    print(f"\n[복원 장면에 사용한 스케일: {selected.label}]")
    scaled_translation = selected.translation_m
    restored_vertices = selected.model_points_m @ scene.camera_rotation
    # Anchor the debug world view at the known horizontal camera position.
    world_displacement = scene.camera_rotation.T @ scaled_translation
    restored_xy = scene.camera_position[:2] + world_displacement[:2]
    restored_center = np.r_[restored_xy, -restored_vertices[:, 2].min()]
    restored_vertices += restored_center

    edge_lengths = np.array([
        np.linalg.norm(restored_vertices[a] - restored_vertices[b]) for a, b in EDGES
    ])
    edge_axes = np.array([
        np.flatnonzero(CORNER_SIDES[a] != CORNER_SIDES[b]).item() for a, b in EDGES
    ])
    restored_lengths = np.sort([edge_lengths[edge_axes == axis].mean() for axis in range(3)])
    original_lengths = np.sort(scene.lengths)
    length_errors = np.abs(restored_lengths - original_lengths)
    max_vertex_error = max_corner_error(scene.vertices, restored_vertices)
    print("\n[직육면체 크기 복원]")
    print("원본 변 길이 (m, 짧은 순):", np.round(original_lengths, 9))
    print("복원한 변 길이 (m, 짧은 순):", np.round(restored_lengths, 9))
    print("변 길이 절대 오차 (m):", length_errors)
    print(f"양방향 최대 최근접 꼭짓점 오차: {max_vertex_error:.3e} m")
    print(f"크기 일치 여부 (각 변 오차 1e-6 m 이하): {'일치' if length_errors.max() <= 1e-6 else '불일치'}")

    verdict, details = reconstruction_status(max_vertex_error)
    print(f"{verdict} ({details})")

    restored_camera_position = restored_center - world_displacement
    restored_image = project_cuboid(
        restored_vertices, restored_camera_position, scene.camera_rotation, scene.intrinsics,
    )
    return restored_vertices, *restored_image, restored_camera_position


def run_trial(rng, *, elapsed, phase, camera_position, use_depth):
    """Orchestrate the three stages, then build the debug figure."""
    scene = create_simulation_scene(elapsed, phase, camera_position)
    capture = simulate_observations(scene, rng, use_depth=use_depth)
    observations = capture.observations
    error = capture.error
    estimate = None
    reconstruction = None
    displayed_pixels = observations.detected_pixels if observations is not None else None
    print("원본 변 길이 (m):", np.round(scene.lengths, 4))
    print("실제 카메라 위치 (m):", np.round(scene.camera_position, 9))
    if observations is not None:
        # The synthetic surface samples are noise-free.
        try:
            estimate = solve_observations(observations, rng, fit_threshold=1e-6)
        except ValueError as exc:
            error = str(exc)
        else:
            displayed_pixels = estimate.used_pixels
            reconstruction = report_and_render_reconstruction(scene, observations, estimate)
    if error:
        print(f"이동 추정 건너뜀: {error}")
    return make_figure(
        scene.vertices, *capture.reference, camera_position=scene.camera_position,
        detected_pixels=displayed_pixels,
        search=estimate.search if estimate is not None else None,
        debug_message=f"이동 추정 건너뜀<br>{error}" if error else None,
        reconstruction=reconstruction,
    )


def camera_controls_script():
    return Path(__file__).with_name("cuboid-camera-controls.js").read_text(encoding="utf-8")


def write_snapshot(fig, output):
    """Publish a complete HTML snapshot so readers never see a partial write."""
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        try:
            fig.write_html(temporary_file, auto_open=False, post_script=camera_controls_script())
            temporary_file.close()
            temporary_path.replace(output)
        finally:
            temporary_path.unlink(missing_ok=True)


def initial_simulation():
    """Reproduce the seed-507 near-tie with a 5 mm camera shift along world X."""
    rng = np.random.default_rng(507)
    phase = rng.uniform(0, 2 * np.pi, size=6)
    xy = rng.uniform(-1.0, 1.0, size=2)
    camera_position = np.r_[xy, rng.uniform(1.0, 1.6)]
    camera_position[0] -= 0.005
    return rng, phase, camera_position


def save_simulation(output, *, use_depth):
    """Write one HTML snapshot for manual viewing."""
    rng, phase, camera_position = initial_simulation()
    fig = run_trial(rng, elapsed=0, phase=phase, camera_position=camera_position, use_depth=use_depth)
    write_snapshot(fig, output)
    print(f"HTML 저장 경로: {output}")


def parse_camera_position(payload):
    """Validate a browser camera request against the preview's XYZ bounds."""
    position = json.loads(payload)
    if (
        not isinstance(position, list) or len(position) != 3
        or any(type(value) not in (int, float) for value in position)
    ):
        raise ValueError("카메라 위치는 숫자 세 개여야 합니다.")
    if not all(lo <= value <= hi for value, (lo, hi) in zip(position, ((-1, 1), (-1, 1), (0.4, 2.2)))):
        raise ValueError("카메라 위치가 조절 범위를 벗어났습니다.")
    return np.asarray(position, dtype=float)


def serve_simulation(*, use_depth):
    """Serve one fixed cuboid and recompute its pose on explicit browser requests."""
    script = camera_controls_script()

    def render_at(camera_position=None):
        rng, phase, initial = initial_simulation()
        if camera_position is None:
            camera_position = initial
        fig = run_trial(
            rng, elapsed=0, phase=phase,
            camera_position=camera_position, use_depth=use_depth,
        )
        fig.layout.meta["cameraPreview"]["recalculateUrl"] = "/recalculate"
        fig.update_layout(uirevision="cuboid-camera")
        return fig

    class SimulationHandler(BaseHTTPRequestHandler):
        def reply(self, status, content_type, body):
            body = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            fig = render_at()
            self.reply(200, "text/html", fig.to_html(post_script=script))

        def do_POST(self):
            if self.path != "/recalculate":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, "text/plain", "카메라 위치를 JSON으로 보내야 합니다.")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("카메라 위치 요청 크기가 유효하지 않습니다.")
                camera_position = parse_camera_position(self.rfile.read(length))
            except (ValueError, UnicodeError) as error:
                self.reply(400, "text/plain", str(error))
                return
            self.reply(200, "application/json", render_at(camera_position).to_json())

    with ThreadingHTTPServer(("127.0.0.1", 0), SimulationHandler) as server:
        print(f"브라우저 주소: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n카메라 재계산 서버를 종료했습니다.")


if __name__ == "__main__":
    parser = ArgumentParser(description="직육면체의 이동 및 스케일을 복원합니다.")
    depth_options = parser.add_mutually_exclusive_group()
    depth_options.add_argument("--depth", action="store_true", help="깊이 스케일도 계산하고 우선 사용")
    depth_options.add_argument("--no-depth", dest="depth", action="store_false", help="바닥 평면만 사용 (기본값)")
    parser.set_defaults(depth=False)
    parser.add_argument("--serve", action="store_true", help="브라우저에서 카메라 위치를 바꿔 Python 재계산")
    args = parser.parse_args()
    if args.serve:
        serve_simulation(use_depth=args.depth)
    else:
        save_simulation(Path("cuboid-projection.html").resolve(), use_depth=args.depth)
