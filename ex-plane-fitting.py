import numpy as np
import plotly.graph_objects as go

DEFAULT_PLANE_BOUNDS = ((-1.0, 1.0), (-1.0, 1.0))
DEFAULT_PLANE_POINT = (0.0, 0.0, 0.5)


def sample_plane_point_cloud(
    normal=(0.15, -0.25, 1.0),
    point_on_plane=DEFAULT_PLANE_POINT,
    *,
    plane_bounds=DEFAULT_PLANE_BOUNDS,
    noise_std=0.005,
    num_samples=None,
    seed=None,
):
    """Return unit-normal plane coefficients and an (N, 3) point array.

    plane_bounds contains the (min, max) intervals along the plane's local
    U and V axes, in meters relative to point_on_plane. Gaussian noise
    with standard deviation noise_std is applied along the normal.
    num_samples controls FPS; None returns all 4,096 candidate points.
    """
    if num_samples is not None and (
        isinstance(num_samples, (bool, np.bool_))
        or not isinstance(num_samples, (int, np.integer))
        or num_samples < 0
    ):
        raise ValueError("num_samples must be a nonnegative integer or None")

    normal = np.asarray(normal, dtype=float)
    point_on_plane = np.asarray(point_on_plane, dtype=float)
    if normal.shape != (3,) or point_on_plane.shape != (3,):
        raise ValueError("normal and point_on_plane must have three components")
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm == 0 or not np.isfinite(point_on_plane).all():
        raise ValueError("provide a finite, nonzero normal and a finite point")
    normal = normal / norm
    d = -float(normal @ point_on_plane)

    bounds = np.asarray(plane_bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(
        bounds[:, 0] >= bounds[:, 1]
    ):
        raise ValueError("plane_bounds must contain two increasing finite intervals")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    candidate_count = max(4096, 4 * (num_samples or 0))
    uv = rng.uniform(bounds[:, 0], bounds[:, 1], size=(candidate_count, 2))
    points = point_on_plane + uv @ plane_basis(normal)
    points += rng.normal(0, noise_std, size=(candidate_count, 1)) * normal
    if num_samples is not None and num_samples < len(points):
        points = farthest_point_sample(points, num_samples, rng)
    return (*normal, d), points


def farthest_point_sample(points, count, rng):
    """Pick a seeded first point, then maximize distance to the selected set."""
    if count == 0:
        return points[:0]

    selected = np.empty(count, dtype=np.intp)
    nearest_squared = np.full(len(points), np.inf)
    index = rng.integers(len(points))

    for i in range(count):
        selected[i] = index
        delta = points - points[index]
        squared = np.einsum("ij,ij->i", delta, delta)
        np.minimum(nearest_squared, squared, out=nearest_squared)
        nearest_squared[index] = -np.inf
        index = np.argmax(nearest_squared)

    return points[selected]


def fit_plane_ransac(points, *, distance_threshold=0.02, max_trials=500, seed=None):
    """Return unit-normal plane coefficients and a boolean inlier mask."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("points must have shape (N, 3) with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    if not np.isfinite(distance_threshold) or distance_threshold <= 0:
        raise ValueError("distance_threshold must be positive and finite")
    if not isinstance(max_trials, (int, np.integer)) or max_trials < 1:
        raise ValueError("max_trials must be a positive integer")

    rng = np.random.default_rng(seed)
    best_mask = None
    best_score = (2, -np.inf)
    for _ in range(max_trials):
        p, q, r = points[rng.choice(len(points), size=3, replace=False)]
        pq, pr = q - p, r - p
        normal = np.cross(pq, pr)
        norm = np.linalg.norm(normal)
        if norm <= 1e-12 * np.linalg.norm(pq) * np.linalg.norm(pr):
            continue

        normal /= norm
        distances = np.abs(points @ normal - p @ normal)
        mask = distances <= distance_threshold
        count = np.count_nonzero(mask)
        score = (count, -np.sum(distances[mask] ** 2))
        if count >= 3 and score > best_score:
            best_score, best_mask = score, mask

    if best_mask is None:
        raise ValueError("could not find a plane from non-collinear points")

    # Refine the winning model by minimizing orthogonal distances.
    inliers = points[best_mask]
    center = inliers.mean(axis=0)
    _, _, axes = np.linalg.svd(inliers - center, full_matrices=False)
    normal = axes[-1]
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    d = -float(normal @ center)
    mask = np.abs(points @ normal + d) <= distance_threshold
    return (*normal, d), mask


def plane_basis(normal):
    """Return orthonormal U and V directions on the plane."""
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = axis - (axis @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    return np.stack((tangent, np.cross(normal, tangent)))


def plot_plane_and_points(
    plane, points, *, point_on_plane=DEFAULT_PLANE_POINT,
    plane_bounds=DEFAULT_PLANE_BOUNDS, fitted_plane=None,
):
    """Plot the plane patches and sampled points."""
    center = np.asarray(point_on_plane, dtype=float)
    uu, vv = np.meshgrid(*plane_bounds)
    uv = np.stack((uu, vv), axis=-1)

    fig = go.Figure()
    surfaces = [(plane, "실제 평면", "royalblue")]
    if fitted_plane is not None:
        surfaces.append((fitted_plane, "RANSAC 피팅 평면", "red"))
    for coefficients, label, color in surfaces:
        normal = np.asarray(coefficients[:3], dtype=float)
        origin = center - (center @ normal + coefficients[3]) * normal
        xx, yy, zz = np.moveaxis(origin + uv @ plane_basis(normal), -1, 0)
        fig.add_surface(
            x=xx, y=yy, z=zz, name=label,
            colorscale=[[0, color], [1, color]],
            opacity=0.35, showscale=False, showlegend=True,
        )
    fig.add_scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode="markers", name="측정 점군",
        marker=dict(size=2, color="darkorange"),
    )
    axis_length = 2.0
    arrow_length = 0.1
    for label, direction, color in zip(
        ("X", "Y", "Z"), np.eye(3), ("red", "green", "blue")
    ):
        shaft_end = (axis_length - arrow_length) * direction
        tip = axis_length * direction
        start = -tip
        fig.add_scatter3d(
            x=[start[0], shaft_end[0]],
            y=[start[1], shaft_end[1]],
            z=[start[2], shaft_end[2]],
            mode="lines", name=label, legendgroup=label,
            line=dict(color=color, width=6),
            hoverinfo="skip",
        )
        fig.add_cone(
            x=[tip[0]], y=[tip[1]], z=[tip[2]],
            u=[arrow_length * direction[0]],
            v=[arrow_length * direction[1]],
            w=[arrow_length * direction[2]],
            anchor="tip", sizemode="raw", sizeref=1,
            colorscale=[[0, color], [1, color]],
            name=label, legendgroup=label, showlegend=False,
            showscale=False, hoverinfo="skip",
        )
    fig.update_layout(
        title="평면과 샘플 점군",
        scene=dict(
            aspectmode="data",
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
        ),
    )
    return fig


if __name__ == "__main__":
    plane_bounds = ((-1.0, 1.0), (-1.0, 1.0))
    plane, points = sample_plane_point_cloud(
        plane_bounds=plane_bounds, seed=42, noise_std=0.01, num_samples=100,
    )
    threshold = 0.05
    fitted_plane, inlier_mask = fit_plane_ransac(
        points, distance_threshold=threshold, seed=42,
    )
    true_normal = np.asarray(plane[:3])
    fitted_normal = np.asarray(fitted_plane[:3])
    angle = np.degrees(np.arctan2(
        np.linalg.norm(np.cross(true_normal, fitted_normal)),
        abs(true_normal @ fitted_normal),
    ))
    center_error = abs(fitted_normal @ DEFAULT_PLANE_POINT + fitted_plane[3])

    for label, (a, b, c, d) in (
        ("실제 평면 (파란색)", plane),
        ("RANSAC 피팅 평면 (빨간색)", fitted_plane),
    ):
        print(f"[{label}]")
        print(f"{a:.6f}x {b:+.6f}y {c:+.6f}z {d:+.6f} = 0")
        print()

    print("[피팅 오차]")
    print(f"법선 각도 차이: {angle:.4f}°")
    print(f"실제 평면 중심에서 피팅 평면까지 수직 거리: {center_error * 1000:.2f} mm")
    print(f"인라이어: {inlier_mask.sum()}/{len(points)}개 (거리 기준 {threshold:.2f} m)")
    fig = plot_plane_and_points(
        plane, points, plane_bounds=plane_bounds, fitted_plane=fitted_plane,
    )
    fig.write_html("plane-point-cloud.html", auto_open=True)
