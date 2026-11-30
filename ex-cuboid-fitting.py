from itertools import product

import numpy as np
import plotly.graph_objects as go


CORNER_SIDES = np.array(list(product((0, 1), repeat=3)))
FACE_COLORS = ("#d94841", "#f07845", "#147d64", "#42ad98", "#2759aa", "#508ce5")


def sample_cuboid(rng, num_samples=1024):
    """Generate an axis-aligned cuboid centered at zero and sample its surface."""
    lengths = rng.uniform(0.1, 1.0, size=3)
    corners = (CORNER_SIDES - 0.5) * lengths
    return lengths, corners, sample_cuboid_surface(lengths, rng, num_samples)


def sample_cuboid_surface(lengths, rng, num_samples=1024):
    """Return FPS samples from the supplied axis-aligned cuboid surface."""
    half = np.asarray(lengths, dtype=float) / 2
    # Give each face its own candidate pool, including on thin cuboids.
    candidates_per_face = max(2048, num_samples)
    faces = []
    for axis, sign in product(range(3), (-1, 1)):
        points = rng.uniform(-half, half, size=(candidates_per_face, 3))
        points[:, axis] = sign * half[axis]
        faces.append(points)

    candidates = np.concatenate(faces)
    selected = np.empty(num_samples, dtype=int)
    nearest = np.full(len(candidates), np.inf)
    index = rng.integers(len(candidates))
    for i in range(num_samples):
        selected[i] = index
        delta = candidates - candidates[index]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        nearest[index] = -np.inf
        index = np.argmax(nearest)
    return candidates[selected]


def find_cuboid_planes(points, rng, *, threshold=0.001, trials=500):
    """Extract six planes ax+by+cz+d=0 by removing each RANSAC consensus."""
    planes = []
    remaining = np.asarray(points, dtype=float)
    counts = []
    for face in range(6):
        if len(remaining) < 3:
            raise ValueError(f"Only {face} faces found before running out of points")

        best_mask = None
        best_score = (2, -np.inf)
        for _ in range(trials):
            a, b, c = remaining[rng.choice(len(remaining), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(normal)
            if norm <= 1e-12:
                continue
            normal /= norm
            distances = np.abs(remaining @ normal - a @ normal)
            mask = distances <= threshold
            score = (np.count_nonzero(mask), -np.sum(distances[mask] ** 2))
            if score > best_score:
                best_mask, best_score = mask, score

        if best_mask is None:
            raise ValueError(f"No plane found for face {face + 1}")
        inliers = remaining[best_mask]
        center = inliers.mean(axis=0)
        _, _, axes = np.linalg.svd(inliers - center, full_matrices=False)
        normal = axes[-1]
        d = -normal @ center
        planes.append(np.r_[normal, d])
        counts.append(len(inliers))
        remaining = remaining[~best_mask]

    return np.array(planes), counts


def intersect_cuboid_planes(planes):
    """Pair opposite faces by parallel normals and intersect adjacent triples."""
    available = list(range(6))
    pairs = []
    while available:
        first = available.pop(0)
        other = max(available, key=lambda i: abs(planes[first, :3] @ planes[i, :3]))
        if abs(planes[first, :3] @ planes[other, :3]) < 0.95:
            raise ValueError("Could not pair nearly parallel cuboid faces")
        available.remove(other)
        pairs.append((first, other))

    corners = []
    for sides in CORNER_SIDES:
        adjacent = planes[[pair[side] for pair, side in zip(pairs, sides)]]
        normals = adjacent[:, :3]
        if abs(np.linalg.det(normals)) < 0.1:
            raise ValueError("Adjacent faces do not define a stable corner")
        corners.append(np.linalg.solve(normals, -adjacent[:, 3]))
    return np.array(corners), pairs


def fit_normalized_cuboid(points, rng, *, threshold=0.001):
    """Fit a cuboid cloud and return centered unit-radius corners in topology order."""
    planes, inlier_counts = find_cuboid_planes(points, rng, threshold=threshold)
    corners, _ = intersect_cuboid_planes(planes)
    corners -= corners.mean(axis=0)
    radius = np.linalg.norm(corners, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("The fitted cuboid must have a positive finite radius")
    return planes, inlier_counts, corners / radius


def add_virtual_camera(fig, *, distance=2.0, fov_degrees=50.0):
    """Draw an origin-facing pinhole camera with a square image plane."""
    camera_direction = np.array([1.0, -1.0, 0.7])
    position = distance * camera_direction / np.linalg.norm(camera_direction)
    forward = -position / distance
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # Draw the image-plane cross section at the depth of the target.
    half_extent = distance * np.tan(np.radians(fov_degrees / 2))
    corners = half_extent * np.array([-right - up, right - up, right + up, -right + up])
    segments = [*zip(corners, np.roll(corners, -1, axis=0))]
    segments.extend((position, corner) for corner in corners)
    x, y, z = zip(*[
        point for start, end in segments for point in (start, end, (None,) * 3)
    ])
    color = "#0891b2"
    fig.add_scatter3d(
        x=x, y=y, z=z, mode="lines",
        name=f"가상 카메라 · FOV {fov_degrees:g}°",
        line=dict(color=color, width=3), legendgroup="camera", hoverinfo="skip",
    )
    fig.add_scatter3d(
        x=[position[0], 0], y=[position[1], 0], z=[position[2], 0],
        mode="lines", line=dict(color=color, width=3, dash="dot"),
        legendgroup="camera", showlegend=False, hoverinfo="skip",
    )
    fig.add_scatter3d(
        x=[position[0]], y=[position[1]], z=[position[2]],
        mode="markers+text", text=["카메라"], textposition="top center",
        marker=dict(size=6, color=color), legendgroup="camera", showlegend=False,
        hovertemplate="카메라 (%{x:.2f}, %{y:.2f}, %{z:.2f}) m<extra></extra>",
    )


def plot_cuboid(points, original, recovered, pairs, *, yaw=0.0):
    fig = go.Figure()
    fig.add_scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode="markers", name="FPS 샘플", marker=dict(size=2, color="#e78020"),
    )

    # The corner order within each face is 00, 01, 10, 11.
    for axis, side in product(range(3), (0, 1)):
        face = recovered[CORNER_SIDES[:, axis] == side]
        index = pairs[axis][side]
        fig.add_mesh3d(
            x=face[:, 0], y=face[:, 1], z=face[:, 2],
            i=[0, 0], j=[1, 3], k=[3, 2], color=FACE_COLORS[index],
            opacity=0.3, flatshading=True, name=f"검출 면 {index + 1}",
            showlegend=True,
        )

    edges = [
        (i, j) for i in range(8) for j in range(i + 1, 8)
        if np.count_nonzero(CORNER_SIDES[i] != CORNER_SIDES[j]) == 1
    ]
    for corners, label, color, dash in (
        (original, "원본 직육면체", "#384253", "dash"),
        (recovered, "복원 직육면체", "#b91c1c", "solid"),
    ):
        x, y, z = zip(*[
            point for i, j in edges for point in (corners[i], corners[j], (None,) * 3)
        ])
        fig.add_scatter3d(
            x=x, y=y, z=z, mode="lines", name=label,
            line=dict(color=color, width=5, dash=dash),
        )

    fig.add_scatter3d(
        x=recovered[:, 0], y=recovered[:, 1], z=recovered[:, 2],
        mode="markers+text", name="복원 꼭짓점",
        text=[str(i) for i in range(1, 9)], textposition="top center",
        marker=dict(size=5, color="#791a20"),
    )
    axis_length = 1.5
    arrow_length = 0.12
    for label, direction, color in zip("XYZ", np.eye(3), ("red", "green", "blue")):
        tip = axis_length * direction
        shaft = np.stack((-tip, tip - arrow_length * direction))
        fig.add_scatter3d(
            x=shaft[:, 0], y=shaft[:, 1], z=shaft[:, 2],
            mode="lines", name=label, showlegend=False, hoverinfo="skip",
            line=dict(color=color, width=5),
        )
        u, v, w = arrow_length * direction
        fig.add_cone(
            x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[u], v=[v], w=[w],
            anchor="tip", sizemode="raw", sizeref=1,
            colorscale=[[0, color], [1, color]], showscale=False,
            showlegend=False, hoverinfo="skip",
        )

    fig.add_surface(
        x=[[-1.0, 1.0], [-1.0, 1.0]], y=[[0.0, 0.0], [0.0, 0.0]],
        z=[[-0.65, -0.65], [0.65, 0.65]],
        colorscale=[[0, "#64748b"], [1, "#64748b"]],
        opacity=0.16, name="XZ 기준 평면", showscale=False,
        showlegend=True, hoverinfo="skip",
    )
    cosine, sine = np.cos(yaw), np.sin(yaw)
    # Use the projected ray on +X or -X, whichever forms the acute angle.
    reference = 0.0 if cosine >= 0 else np.pi
    turn = np.arctan2(sine, abs(cosine)) * (1 if cosine >= 0 else -1)
    angles = reference + np.linspace(0, turn, 48)
    radius = 0.85
    arc_x, arc_y = radius * np.cos(angles), radius * np.sin(angles)
    color = "#7836bb"
    fig.add_scatter3d(
        x=[arc_x[0], 0, arc_x[-1]], y=[arc_y[0], 0, arc_y[-1]], z=[0, 0, 0],
        mode="lines", name="XZ 평면과의 각도", legendgroup="angle",
        line=dict(color=color, width=4, dash="dot"), hoverinfo="skip",
    )
    fig.add_scatter3d(
        x=arc_x, y=arc_y, z=np.zeros_like(angles),
        mode="lines", legendgroup="angle", showlegend=False,
        line=dict(color=color, width=8), hoverinfo="skip",
    )
    middle = reference + turn / 2
    fig.add_scatter3d(
        x=[(radius + 0.12) * np.cos(middle)],
        y=[(radius + 0.12) * np.sin(middle)], z=[0],
        mode="text", text=[f"{abs(np.degrees(turn)):.1f}°"],
        textfont=dict(color=color, size=17),
        legendgroup="angle", showlegend=False, hoverinfo="skip",
    )

    add_virtual_camera(fig)
    fig.update_layout(
        title="직육면체 점군의 RANSAC 복원",
        scene=dict(
            aspectmode="data",
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
        ),
    )
    return fig


if __name__ == "__main__":
    rng = np.random.default_rng()
    lengths, original, points = sample_cuboid(rng)
    yaw = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    original = original @ rotation.T
    points = points @ rotation.T

    planes, counts = find_cuboid_planes(points, rng)
    recovered, pairs = intersect_cuboid_planes(planes)

    print("[원본 직육면체]")
    print("X, Y, Z 변 길이 (m):", np.round(lengths, 6))
    print(f"Z축 회전각: {np.degrees(yaw):.2f}°")
    acute = np.degrees(np.arctan2(abs(s), abs(c)))
    print(f"로컬 X축과 XZ 평면 사이 각도: {acute:.2f}°")
    print(f"FPS 샘플: {len(points)}개\n")
    print("[RANSAC 검출 면]")
    for i, ((a, b, c, d), count) in enumerate(zip(planes, counts), 1):
        print(f"{i}. {a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0 ({count}개)")
    print("\n[복원 꼭짓점 (m)]")
    for i, point in enumerate(recovered, 1):
        print(f"{i}. " + ", ".join(f"{coordinate:.6f}" for coordinate in point))

    fig = plot_cuboid(points, original, recovered, pairs, yaw=yaw)
    fig.write_html("cuboid-ransac.html", auto_open=True)
