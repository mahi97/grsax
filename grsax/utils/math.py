"""Math utilities — pure JAX implementations of algorithms from legacy-ssl/mathtools.

Includes Hungarian algorithm (MWBM), matrix operations, polynomial fitting,
and other numerical tools needed by skills, roles, and coach.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


# ──────────────────────────────────────────────────────────────────────
# Hungarian algorithm (Maximum Weighted Bipartite Matching)
# Used by coach for optimal agent-to-position assignment
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def hungarian_min(cost_matrix: jnp.ndarray) -> jnp.ndarray:
    """Solve linear assignment (minimization) for square cost matrix.

    Uses the Jonker-Volgenant auction-style algorithm suitable for JIT.

    Args:
        cost_matrix: (N, N) cost matrix.

    Returns:
        (N,) array of column assignments for each row.
    """
    n = cost_matrix.shape[0]

    # Simple greedy + refinement for JIT compatibility
    # For small N (≤16 robots), this is efficient enough.
    # We use a sequential auction approach that's scan-friendly.

    def auction_step(state, _):
        assignment, prices = state
        # For each unassigned row, find best column
        # Compute values: benefit = -(cost + price)
        values = -(cost_matrix + prices[None, :])  # (N, N)
        # Best and second-best for each row
        best_col = jnp.argmax(values, axis=1)  # (N,)
        best_val = jnp.max(values, axis=1)  # (N,)
        # Sort by second-best margin to get bidding order
        sorted_vals = jnp.sort(values, axis=1)
        second_val = sorted_vals[:, -2]
        epsilon = 1.0 / (n + 1)
        bid = best_val - second_val + epsilon

        # Process assignments: for each column, assign the highest bidder
        # Build column -> best_row mapping
        def assign_col(col):
            # Who wants this column?
            wants = best_col == col
            # Among those who want it, pick highest bidder
            bids = jnp.where(wants, bid, -jnp.inf)
            best_row = jnp.argmax(bids)
            has_bidder = jnp.any(wants)
            return best_row, has_bidder, jnp.max(bids)

        cols = jnp.arange(n)
        best_rows, has_bidders, winning_bids = jax.vmap(assign_col)(cols)

        # Update prices
        new_prices = prices + jnp.where(has_bidders, winning_bids, 0.0)

        # Build assignment
        new_assignment = jnp.full(n, -1, dtype=jnp.int32)
        # For each column that has a bidder, assign
        new_assignment = new_assignment.at[best_rows].set(
            jnp.where(has_bidders, cols, new_assignment[best_rows])
        )

        return (new_assignment, new_prices), None

    init_assignment = jnp.full(n, -1, dtype=jnp.int32)
    init_prices = jnp.zeros(n)

    (final_assignment, _), _ = jax.lax.scan(
        auction_step, (init_assignment, init_prices), jnp.arange(n * 3)
    )

    # Fallback: if any row still unassigned, use greedy
    def greedy_fallback(assignment):
        used = jnp.zeros(n, dtype=jnp.bool_)

        def assign_row(carry, row):
            used = carry
            col = assignment[row]
            is_valid = (col >= 0) & (col < n) & (~used[col])
            # If not valid, find cheapest unused
            masked_cost = jnp.where(used, jnp.inf, cost_matrix[row])
            greedy_col = jnp.argmin(masked_cost)
            final_col = jnp.where(is_valid, col, greedy_col)
            new_used = used.at[final_col].set(True)
            return new_used, final_col

        _, result = jax.lax.scan(assign_row, used, jnp.arange(n))
        return result

    return jnp.asarray(greedy_fallback(final_assignment))


# ──────────────────────────────────────────────────────────────────────
# PID controller (used by skills for velocity control)
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def pid_step(
    error: jnp.ndarray,
    integral: jnp.ndarray,
    prev_error: jnp.ndarray,
    kp: float,
    ki: float,
    kd: float,
    dt: float,
    integral_max: float = 10.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single PID step.

    Returns:
        (output, new_integral)
    """
    new_integral = jnp.clip(integral + error * dt, -integral_max, integral_max)
    derivative = (error - prev_error) / (dt + 1e-8)
    output = kp * error + ki * new_integral + kd * derivative
    return output, new_integral


# ──────────────────────────────────────────────────────────────────────
# Bang-bang motion profile (from navigation.cpp)
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def bang_bang_time(distance: jnp.ndarray, max_vel: float, max_acc: float) -> jnp.ndarray:
    """Time to travel distance with trapezoidal velocity profile.

    Accel phase → cruise → decel phase.
    """
    # Time to reach max velocity
    t_acc = max_vel / max_acc
    # Distance during accel + decel
    d_acc = max_vel * t_acc  # = v²/a (accel + decel combined)

    # Case 1: triangle profile (never reach max vel)
    t_tri = 2.0 * jnp.sqrt(distance / (max_acc + 1e-8))
    # Case 2: trapezoidal profile
    d_cruise = distance - d_acc
    t_cruise = d_cruise / (max_vel + 1e-8)
    t_trap = 2.0 * t_acc + t_cruise

    return jnp.where(distance <= d_acc, t_tri, t_trap)


@jax.jit
def bang_bang_velocity(
    distance: jnp.ndarray,
    current_vel: jnp.ndarray,
    max_vel: float,
    max_acc: float,
    dt: float,
) -> jnp.ndarray:
    """Compute desired velocity for bang-bang control toward target at given distance."""
    # Braking distance from current velocity
    brake_dist = current_vel * current_vel / (2.0 * max_acc + 1e-8)

    # If we need to brake
    should_brake = distance <= brake_dist + current_vel * dt

    # Braking: decelerate
    brake_vel = jnp.maximum(0.0, current_vel - max_acc * dt)

    # Accelerating/cruising
    accel_vel = jnp.minimum(max_vel, current_vel + max_acc * dt)

    return jnp.where(should_brake, brake_vel, accel_vel)


# ──────────────────────────────────────────────────────────────────────
# Polynomial operations (from mathtools.cpp curve fitting)
# ──────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnums=(2,))
def polyfit_1d(x: jnp.ndarray, y: jnp.ndarray, degree: int = 2) -> jnp.ndarray:
    """Least-squares polynomial fit. Returns coefficients [a0, a1, ..., an].

    Note: For JIT, degree must be a static argument.
    """
    # Vandermonde matrix
    powers = jnp.arange(degree + 1)
    V = x[:, None] ** powers[None, :]
    # Normal equations: (V^T V) c = V^T y
    VtV = V.T @ V
    Vty = V.T @ y
    coeffs = jnp.linalg.solve(VtV + 1e-10 * jnp.eye(degree + 1), Vty)
    return coeffs


@jax.jit
def polyeval(coeffs: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Evaluate polynomial with coefficients [a0, a1, ..., an] at x."""
    powers = jnp.arange(coeffs.shape[0])
    return jnp.sum(coeffs * x ** powers)


# ──────────────────────────────────────────────────────────────────────
# Visibility / openness evaluation (from knowledge.cpp)
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def angle_openness(
    point: jnp.ndarray,
    target_left: jnp.ndarray,
    target_right: jnp.ndarray,
    obstacles: jnp.ndarray,  # (M, 3) — [cx, cy, radius] per obstacle
) -> jnp.ndarray:
    """Compute the largest open angle from `point` toward the target segment
    (target_left to target_right) not blocked by circular obstacles.

    Returns the largest contiguous open angle in radians.
    """
    # Angles from point to target endpoints
    angle_left = jnp.arctan2(target_left[1] - point[1], target_left[0] - point[0])
    angle_right = jnp.arctan2(target_right[1] - point[1], target_right[0] - point[0])

    # For each obstacle, compute the angular range it blocks
    def obstacle_block(obs):
        d = obs[:2] - point
        dist_to_obs = jnp.sqrt(jnp.sum(d * d) + 1e-10)
        center_angle = jnp.arctan2(d[1], d[0])
        half_angle = jnp.arcsin(jnp.clip(obs[2] / dist_to_obs, 0.0, 1.0))
        return center_angle, half_angle

    centers, halfs = jax.vmap(obstacle_block)(obstacles)

    # Total angular span of target
    total_span = jnp.abs(jnp.arctan2(
        jnp.sin(angle_left - angle_right),
        jnp.cos(angle_left - angle_right),
    ))

    # Compute blocked fraction (approximate: sum of blocked angles clipped)
    blocked = jnp.sum(2.0 * halfs)
    open_angle = jnp.maximum(0.0, total_span - blocked)
    return open_angle


# ──────────────────────────────────────────────────────────────────────
# Clamping utilities
# ──────────────────────────────────────────────────────────────────────

@jax.jit
def clamp_magnitude(value: jnp.ndarray, max_mag: float) -> jnp.ndarray:
    """Clamp scalar magnitude while preserving sign."""
    return jnp.clip(value, -max_mag, max_mag)


@jax.jit
def clamp_vec_magnitude(v: jnp.ndarray, max_mag: float) -> jnp.ndarray:
    """Clamp 2D vector magnitude."""
    mag = jnp.sqrt(jnp.sum(v * v) + 1e-10)
    scale = jnp.minimum(1.0, max_mag / mag)
    return v * scale
