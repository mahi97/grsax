"""Pure JAX 2D geometry primitives — jit/vmap compatible.

Ported from legacy-ssl/geom/ (librcsc-derived). All operations use jnp arrays
and avoid Python-level branching on traced values. Coordinates: X along field
length, Y along field width.

Convention: points are (2,) arrays, angles in radians.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from functools import partial

EPSILON = 1e-6
INF = 1e10

# ──────────────────────────────────────────────────────────────────────
# Vector2D operations (on plain (2,) jnp arrays)
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def vec2(x: float, y: float) -> jnp.ndarray:
    return jnp.array([x, y])


@jax.jit
def norm(v: jnp.ndarray) -> jnp.ndarray:
    """Euclidean norm."""
    return jnp.sqrt(jnp.sum(v * v) + EPSILON * EPSILON)


@jax.jit
def normalize(v: jnp.ndarray) -> jnp.ndarray:
    """Unit vector in direction of v."""
    return v / norm(v)


@jax.jit
def dist(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return norm(b - a)


@jax.jit
def dot2d(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return a[0] * b[0] + a[1] * b[1]


@jax.jit
def cross2d(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """2D cross product (scalar z-component)."""
    return a[0] * b[1] - a[1] * b[0]


@jax.jit
def rotate(v: jnp.ndarray, angle: jnp.ndarray) -> jnp.ndarray:
    """Rotate vector by angle (radians) counter-clockwise."""
    c = jnp.cos(angle)
    s = jnp.sin(angle)
    return jnp.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


@jax.jit
def angle_of(v: jnp.ndarray) -> jnp.ndarray:
    """Angle of vector from positive X axis, range (-π, π]."""
    return jnp.arctan2(v[1], v[0])


@jax.jit
def angle_diff(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Signed angular difference, wrapped to (-π, π]."""
    d = a - b
    return jnp.arctan2(jnp.sin(d), jnp.cos(d))


@jax.jit
def angle_normalize(a: jnp.ndarray) -> jnp.ndarray:
    """Wrap angle to (-π, π]."""
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


@jax.jit
def polar_to_cart(r: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
    return jnp.array([r * jnp.cos(theta), r * jnp.sin(theta)])


# ──────────────────────────────────────────────────────────────────────
# Line2D — infinite line  ax + by + c = 0
# Represented as (3,) array [a, b, c]
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def line_from_points(p1: jnp.ndarray, p2: jnp.ndarray) -> jnp.ndarray:
    """Create line through two points → (a, b, c) where ax+by+c=0."""
    a = p1[1] - p2[1]
    b = p2[0] - p1[0]
    c = -(a * p1[0] + b * p1[1])
    return jnp.array([a, b, c])


@jax.jit
def line_from_point_angle(p: jnp.ndarray, angle: jnp.ndarray) -> jnp.ndarray:
    """Line through point at given angle."""
    d = jnp.array([jnp.cos(angle), jnp.sin(angle)])
    return line_from_points(p, p + d)


@jax.jit
def line_dist(line: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Signed distance from point to line."""
    ab_norm = jnp.sqrt(line[0] ** 2 + line[1] ** 2 + EPSILON * EPSILON)
    return (line[0] * p[0] + line[1] * p[1] + line[2]) / ab_norm


@jax.jit
def line_projection(line: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Project point onto line (closest point on line)."""
    d = line_dist(line, p)
    ab_sq = line[0] ** 2 + line[1] ** 2 + EPSILON * EPSILON
    n = jnp.array([line[0], line[1]]) / jnp.sqrt(ab_sq)
    return p - d * n


@jax.jit
def line_perpendicular(line: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Line perpendicular to given line through point p."""
    # Perpendicular: swap a,b and negate one → (b, -a, c')
    a_perp = line[1]
    b_perp = -line[0]
    c_perp = -(a_perp * p[0] + b_perp * p[1])
    return jnp.array([a_perp, b_perp, c_perp])


@jax.jit
def line_intersection(l1: jnp.ndarray, l2: jnp.ndarray) -> jnp.ndarray:
    """Intersection point of two lines. Returns (INF, INF) if parallel."""
    det = l1[0] * l2[1] - l2[0] * l1[1]
    # Use safe division; parallel lines get (INF, INF)
    safe_det = jnp.where(jnp.abs(det) < EPSILON, EPSILON, det)
    x = (l1[1] * l2[2] - l2[1] * l1[2]) / safe_det
    y = (l2[0] * l1[2] - l1[0] * l2[2]) / safe_det
    is_parallel = jnp.abs(det) < EPSILON
    return jnp.where(is_parallel, jnp.array([INF, INF]), jnp.array([x, y]))


# ──────────────────────────────────────────────────────────────────────
# Segment2D — line segment from p1 to p2
# Represented as (2, 2) array [[x1, y1], [x2, y2]]
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def segment(p1: jnp.ndarray, p2: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([p1, p2])


@jax.jit
def segment_length(seg: jnp.ndarray) -> jnp.ndarray:
    return dist(seg[0], seg[1])


@jax.jit
def segment_direction(seg: jnp.ndarray) -> jnp.ndarray:
    return normalize(seg[1] - seg[0])


@jax.jit
def segment_nearest_point(seg: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Nearest point on segment to point p."""
    d = seg[1] - seg[0]
    len_sq = dot2d(d, d)
    # t parameter clamped to [0, 1]
    t = jnp.clip(dot2d(p - seg[0], d) / (len_sq + EPSILON * EPSILON), 0.0, 1.0)
    return seg[0] + t * d


@jax.jit
def segment_dist(seg: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Distance from point to segment."""
    nearest = segment_nearest_point(seg, p)
    return dist(nearest, p)


@jax.jit
def segment_intersection(s1: jnp.ndarray, s2: jnp.ndarray) -> jnp.ndarray:
    """Intersection of two segments. Returns (INF, INF) if no intersection."""
    line1 = line_from_points(s1[0], s1[1])
    line2 = line_from_points(s2[0], s2[1])
    p = line_intersection(line1, line2)

    # Check p is within both segments
    d1 = s1[1] - s1[0]
    t1 = jnp.where(
        jnp.abs(d1[0]) > EPSILON,
        (p[0] - s1[0][0]) / (d1[0] + EPSILON),
        (p[1] - s1[0][1]) / (d1[1] + EPSILON),
    )
    d2 = s2[1] - s2[0]
    t2 = jnp.where(
        jnp.abs(d2[0]) > EPSILON,
        (p[0] - s2[0][0]) / (d2[0] + EPSILON),
        (p[1] - s2[0][1]) / (d2[1] + EPSILON),
    )
    valid = (t1 >= -EPSILON) & (t1 <= 1.0 + EPSILON) & (t2 >= -EPSILON) & (t2 <= 1.0 + EPSILON)
    return jnp.asarray(jnp.where(valid, p, jnp.array([INF, INF])))


# ──────────────────────────────────────────────────────────────────────
# Circle2D — center + radius
# Represented as (3,) array [cx, cy, r]
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def circle(center: jnp.ndarray, radius: float) -> jnp.ndarray:
    return jnp.array([center[0], center[1], radius])


@jax.jit
def circle_contains(circ: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """True if point is inside or on the circle."""
    d = dist(circ[:2], p)
    return d <= circ[2] + EPSILON


@jax.jit
def circle_circle_intersect(c1: jnp.ndarray, c2: jnp.ndarray) -> jnp.ndarray:
    """True if two circles overlap."""
    d = dist(c1[:2], c2[:2])
    return d <= c1[2] + c2[2]


@jax.jit
def circle_circle_overlap(c1: jnp.ndarray, c2: jnp.ndarray) -> jnp.ndarray:
    """Penetration depth between two circles (0 if no overlap)."""
    d = dist(c1[:2], c2[:2])
    return jnp.maximum(0.0, c1[2] + c2[2] - d)


# ──────────────────────────────────────────────────────────────────────
# Rect2D — axis-aligned bounding box
# Represented as (4,) array [x_min, y_min, x_max, y_max]
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def rect(x_min: float, y_min: float, x_max: float, y_max: float) -> jnp.ndarray:
    return jnp.array([x_min, y_min, x_max, y_max])


@jax.jit
def rect_from_center(center: jnp.ndarray, half_w: float, half_h: float) -> jnp.ndarray:
    return jnp.array([
        center[0] - half_w, center[1] - half_h,
        center[0] + half_w, center[1] + half_h,
    ])


@jax.jit
def rect_contains(r: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """True if point is inside rectangle."""
    return (
        (p[0] >= r[0] - EPSILON) & (p[0] <= r[2] + EPSILON) &
        (p[1] >= r[1] - EPSILON) & (p[1] <= r[3] + EPSILON)
    )


@jax.jit
def rect_nearest_point(r: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Nearest point on or in rectangle to point p."""
    return jnp.array([
        jnp.clip(p[0], r[0], r[2]),
        jnp.clip(p[1], r[1], r[3]),
    ])


@jax.jit
def rect_dist(r: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Distance from point to rectangle boundary (0 if inside)."""
    nearest = rect_nearest_point(r, p)
    return dist(nearest, p)


@jax.jit
def rect_circle_intersect(r: jnp.ndarray, circ: jnp.ndarray) -> jnp.ndarray:
    """True if circle intersects rectangle."""
    nearest = rect_nearest_point(r, circ[:2])
    return dist(nearest, circ[:2]) <= circ[2] + EPSILON


# ──────────────────────────────────────────────────────────────────────
# Triangle2D — three vertices
# Represented as (3, 2) array
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def triangle(p1: jnp.ndarray, p2: jnp.ndarray, p3: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([p1, p2, p3])


@jax.jit
def triangle_area(tri: jnp.ndarray) -> jnp.ndarray:
    """Signed area of triangle (positive if CCW)."""
    return 0.5 * cross2d(tri[1] - tri[0], tri[2] - tri[0])


@jax.jit
def triangle_contains(tri: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Point-in-triangle test using barycentric coordinates."""
    v0 = tri[2] - tri[0]
    v1 = tri[1] - tri[0]
    v2 = p - tri[0]

    d00 = dot2d(v0, v0)
    d01 = dot2d(v0, v1)
    d02 = dot2d(v0, v2)
    d11 = dot2d(v1, v1)
    d12 = dot2d(v1, v2)

    inv_denom = 1.0 / (d00 * d11 - d01 * d01 + EPSILON)
    u = (d11 * d02 - d01 * d12) * inv_denom
    v = (d00 * d12 - d01 * d02) * inv_denom

    return (u >= -EPSILON) & (v >= -EPSILON) & (u + v <= 1.0 + EPSILON)


# ──────────────────────────────────────────────────────────────────────
# Field geometry helpers
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def point_in_penalty_area(
    p: jnp.ndarray,
    field_half_len: float,
    penalty_depth: float,
    penalty_width: float,
    side: float,  # -1.0 for "our" (negative X), +1.0 for "opp" (positive X)
) -> jnp.ndarray:
    """Check if point is inside a penalty area.

    Args:
        p: (2,) point
        field_half_len: half field length (e.g. 6.0 for Div A)
        penalty_depth: penalty area depth (e.g. 1.8)
        penalty_width: penalty area half-width (e.g. 1.8 for 3.6 total)
        side: -1.0 for own goal side, +1.0 for opponent
    """
    half_pw = penalty_width / 2.0
    x_edge = side * field_half_len
    x_inner = x_edge - side * penalty_depth
    x_min = jnp.minimum(x_edge, x_inner)
    x_max = jnp.maximum(x_edge, x_inner)
    return (
        (p[0] >= x_min - EPSILON) & (p[0] <= x_max + EPSILON) &
        (p[1] >= -half_pw - EPSILON) & (p[1] <= half_pw + EPSILON)
    )


@jax.jit
def point_in_field(
    p: jnp.ndarray, field_half_len: float, field_half_wid: float,
) -> jnp.ndarray:
    """Check if point is within field boundaries."""
    return (
        (jnp.abs(p[0]) <= field_half_len + EPSILON) &
        (jnp.abs(p[1]) <= field_half_wid + EPSILON)
    )


@jax.jit
def ball_in_goal(
    ball_pos: jnp.ndarray,
    field_half_len: float,
    goal_width: float,
    goal_depth: float,
    side: float,  # -1.0 or +1.0
) -> jnp.ndarray:
    """Check if ball center is inside a goal."""
    half_gw = goal_width / 2.0
    x_edge = side * field_half_len
    x_back = x_edge + side * goal_depth
    x_min = jnp.minimum(x_edge, x_back)
    x_max = jnp.maximum(x_edge, x_back)
    return (
        (ball_pos[0] >= x_min - EPSILON) & (ball_pos[0] <= x_max + EPSILON) &
        (jnp.abs(ball_pos[1]) <= half_gw + EPSILON)
    )


# ──────────────────────────────────────────────────────────────────────
# Batch operations (for operating on arrays of robots etc.)
# ──────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnums=())
def pairwise_dist(points: jnp.ndarray) -> jnp.ndarray:
    """Pairwise Euclidean distances. points: (N, 2) → (N, N)."""
    diff = points[:, None, :] - points[None, :, :]
    return jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + EPSILON * EPSILON)


@jax.jit
def nearest_point_idx(p: jnp.ndarray, points: jnp.ndarray) -> jnp.ndarray:
    """Index of nearest point in points (N, 2) to p (2,)."""
    dists = jnp.sqrt(jnp.sum((points - p[None, :]) ** 2, axis=-1) + EPSILON * EPSILON)
    return jnp.argmin(dists)
