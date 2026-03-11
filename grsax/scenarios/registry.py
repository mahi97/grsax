"""Built-in training scenarios — 20 scenarios for RL training and evaluation.

Each scenario defines initial conditions, reward functions, and termination
criteria for focused skill/tactic training.

Scenarios:
 1. empty_field — no opponents, practice basic movement
 2. shoot_on_goal — 1v0, ball placed, score on empty goal
 3. shoot_on_gk — 1v1, score against goalkeeper
 4. penalty_kick — penalty kick setup
 5. free_kick — free kick from various positions
 6. corner_kick — corner kick setup
 7. dribble_and_shoot — dribble through defenders, shoot
 8. passing_drill — pass between teammates
 9. 1v1_attack — 1 attacker vs 1 defender
10. 2v1_attack — 2 attackers vs 1 defender
11. 3v2_attack — 3 attackers vs 2 defenders
12. goalkeeper_drill — goalkeeper training
13. breakaway — 1v0 fast break from midfield
14. defend_counter — defend fast counter-attack
15. wall_defense — defend free kick with wall
16. kick_receiver — receive and redirect pass
17. full_5v5 — full 5v5 game
18. full_11v11 — full 11v11 game (Div A)
19. ball_placement — place ball at target position
20. multi_robot_formation — maintain formation while moving
"""

# pyright: reportCallIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp
import chex

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import SimState, MAX_ROBOTS_PER_TEAM
from grsax.physics.world import reset_world
from grsax.utils.geom import dist


# ======================================================================
# Scenario descriptor
# ======================================================================

@chex.dataclass(frozen=True)
class ScenarioSetup:
    """Describes initial conditions for a scenario."""
    ball_pos: jnp.ndarray      # (3,)
    ball_vel: jnp.ndarray      # (3,)
    blue_pos: jnp.ndarray      # (N, 2)
    blue_orient: jnp.ndarray   # (N,)
    blue_active: jnp.ndarray   # (N,) bool
    yellow_pos: jnp.ndarray    # (N, 2)
    yellow_orient: jnp.ndarray # (N,)
    yellow_active: jnp.ndarray # (N,) bool
    max_steps: jnp.ndarray     # () int32


def _pad(arr, n, max_n=MAX_ROBOTS_PER_TEAM):
    """Pad array first axis to max_n."""
    pad_shape = (max_n - n,) + arr.shape[1:]
    return jnp.concatenate([arr, jnp.zeros(pad_shape, dtype=arr.dtype)])


def _active(n, max_n=MAX_ROBOTS_PER_TEAM):
    return jnp.arange(max_n) < n


# ======================================================================
# Scenario definitions
# ======================================================================

def empty_field(cfg: GrsaxConfig) -> ScenarioSetup:
    """1. No opponents, ball at center — practice movement."""
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[-2.0, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(600),
    )


def shoot_on_goal(cfg: GrsaxConfig) -> ScenarioSetup:
    """2. Score on empty goal, ball placed near penalty area."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([hl - 2.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[hl - 2.5, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(300),
    )


def shoot_on_gk(cfg: GrsaxConfig) -> ScenarioSetup:
    """3. 1v1 vs goalkeeper."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([hl - 3.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[hl - 3.5, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.array([[hl - 0.15, 0.0]]), 1),
        yellow_orient=_pad(jnp.array([jnp.pi]), 1),
        yellow_active=_active(1),
        max_steps=jnp.int32(300),
    )


def penalty_kick(cfg: GrsaxConfig) -> ScenarioSetup:
    """4. Penalty kick setup."""
    hl = cfg.field.length / 2.0
    pd = cfg.field.penalty_point
    return ScenarioSetup(
        ball_pos=jnp.array([hl - pd, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[hl - pd - 0.2, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.array([[hl - 0.1, 0.0]]), 1),
        yellow_orient=_pad(jnp.array([jnp.pi]), 1),
        yellow_active=_active(1),
        max_steps=jnp.int32(300),
    )


def free_kick(cfg: GrsaxConfig) -> ScenarioSetup:
    """5. Free kick from midfield area."""
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 2.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-0.3, 2.0],   # kicker
            [2.0, 0.0],    # receiver
            [-3.0, 0.0],   # defender
        ]), 3),
        blue_orient=_pad(jnp.array([0.0, 0.0, 0.0]), 3),
        blue_active=_active(3),
        yellow_pos=_pad(jnp.array([
            [0.5, 2.0],    # wall
            [4.0, 0.0],    # GK
        ]), 2),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi]), 2),
        yellow_active=_active(2),
        max_steps=jnp.int32(600),
    )


def corner_kick(cfg: GrsaxConfig) -> ScenarioSetup:
    """6. Corner kick."""
    hl = cfg.field.length / 2.0
    hw = cfg.field.width / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([hl - 0.05, hw - 0.05, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [hl - 0.4, hw - 0.2],   # kicker
            [hl - 2.0, 0.0],         # striker
        ]), 2),
        blue_orient=_pad(jnp.array([0.0, 0.0]), 2),
        blue_active=_active(2),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],        # GK
            [hl - 1.0, 0.5],         # defender
        ]), 2),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi]), 2),
        yellow_active=_active(2),
        max_steps=jnp.int32(600),
    )


def dribble_and_shoot(cfg: GrsaxConfig) -> ScenarioSetup:
    """7. Dribble through defenders and shoot."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[-0.3, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],
            [2.0, 0.5],
            [2.0, -0.5],
        ]), 3),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi, jnp.pi]), 3),
        yellow_active=_active(3),
        max_steps=jnp.int32(900),
    )


def passing_drill(cfg: GrsaxConfig) -> ScenarioSetup:
    """8. Pass between teammates."""
    return ScenarioSetup(
        ball_pos=jnp.array([-2.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-2.3, 0.0],   # passer
            [2.0, 0.0],    # receiver
        ]), 2),
        blue_orient=_pad(jnp.array([0.0, jnp.pi]), 2),
        blue_active=_active(2),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(600),
    )


def attack_1v1(cfg: GrsaxConfig) -> ScenarioSetup:
    """9. 1 attacker vs 1 defender."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[-0.3, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],  # GK
            [1.0, 0.0],        # defender
        ]), 2),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi]), 2),
        yellow_active=_active(2),
        max_steps=jnp.int32(600),
    )


def attack_2v1(cfg: GrsaxConfig) -> ScenarioSetup:
    """10. 2 attackers vs 1 defender + GK."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-0.3, 0.0],
            [-0.3, 1.5],
        ]), 2),
        blue_orient=_pad(jnp.array([0.0, 0.0]), 2),
        blue_active=_active(2),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],
            [2.0, 0.5],
        ]), 2),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi]), 2),
        yellow_active=_active(2),
        max_steps=jnp.int32(600),
    )


def attack_3v2(cfg: GrsaxConfig) -> ScenarioSetup:
    """11. 3 attackers vs 2 defenders + GK."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-0.3, 0.0],
            [-0.3, 1.5],
            [-0.3, -1.5],
        ]), 3),
        blue_orient=_pad(jnp.array([0.0, 0.0, 0.0]), 3),
        blue_active=_active(3),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],
            [2.0, 0.5],
            [2.0, -0.5],
        ]), 3),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi, jnp.pi]), 3),
        yellow_active=_active(3),
        max_steps=jnp.int32(900),
    )


def goalkeeper_drill(cfg: GrsaxConfig) -> ScenarioSetup:
    """12. Goalkeeper training — ball kicked at goal from various angles."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([2.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.array([-5.0, 0.5, 0.0]),  # incoming shot
        blue_pos=_pad(jnp.array([[-hl + 0.15, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(300),
    )


def breakaway(cfg: GrsaxConfig) -> ScenarioSetup:
    """13. Fast break — 1v0 from midfield."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.array([3.0, 0.0, 0.0]),
        blue_pos=_pad(jnp.array([[-0.5, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.array([[hl - 0.15, 0.0]]), 1),
        yellow_orient=_pad(jnp.array([jnp.pi]), 1),
        yellow_active=_active(1),
        max_steps=jnp.int32(600),
    )


def defend_counter(cfg: GrsaxConfig) -> ScenarioSetup:
    """14. Defend fast counter-attack."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([1.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.array([-4.0, 0.0, 0.0]),
        blue_pos=_pad(jnp.array([
            [-hl + 0.15, 0.0],   # GK
            [-2.0, 0.0],          # defender
        ]), 2),
        blue_orient=_pad(jnp.array([0.0, 0.0]), 2),
        blue_active=_active(2),
        yellow_pos=_pad(jnp.array([
            [0.5, 0.0],
            [0.5, 1.0],
        ]), 2),
        yellow_orient=_pad(jnp.array([jnp.pi, jnp.pi]), 2),
        yellow_active=_active(2),
        max_steps=jnp.int32(600),
    )


def wall_defense(cfg: GrsaxConfig) -> ScenarioSetup:
    """15. Defend free kick with wall."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([-2.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-hl + 0.15, 0.0],
            [-3.5, 0.3],
            [-3.5, -0.3],
            [-3.5, 0.0],
        ]), 4),
        blue_orient=_pad(jnp.array([0.0, 0.0, 0.0, 0.0]), 4),
        blue_active=_active(4),
        yellow_pos=_pad(jnp.array([
            [-2.3, 0.0],   # kicker
        ]), 1),
        yellow_orient=_pad(jnp.array([jnp.pi]), 1),
        yellow_active=_active(1),
        max_steps=jnp.int32(600),
    )


def kick_receiver(cfg: GrsaxConfig) -> ScenarioSetup:
    """16. Receive and redirect incoming pass."""
    return ScenarioSetup(
        ball_pos=jnp.array([-3.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.array([4.0, 0.5, 0.0]),
        blue_pos=_pad(jnp.array([[0.0, 0.5]]), 1),
        blue_orient=_pad(jnp.array([jnp.pi]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(300),
    )


def full_5v5(cfg: GrsaxConfig) -> ScenarioSetup:
    """17. Full 5v5 game."""
    hl = cfg.field.length / 2.0
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-hl + 0.15, 0.0],
            [-2.0, 1.0],
            [-2.0, -1.0],
            [-0.5, 0.5],
            [-0.5, -0.5],
        ]), 5),
        blue_orient=_pad(jnp.zeros(5), 5),
        blue_active=_active(5),
        yellow_pos=_pad(jnp.array([
            [hl - 0.15, 0.0],
            [2.0, 1.0],
            [2.0, -1.0],
            [0.5, 0.5],
            [0.5, -0.5],
        ]), 5),
        yellow_orient=_pad(jnp.full(5, jnp.pi), 5),
        yellow_active=_active(5),
        max_steps=jnp.int32(9000),  # 2.5 min at 60fps
    )


def full_11v11(cfg: GrsaxConfig) -> ScenarioSetup:
    """18. Full 11v11 game (Division A)."""
    hl = cfg.field.length / 2.0
    n = 11
    blue_xs = jnp.linspace(-hl + 0.3, -0.5, n)
    blue_ys = jnp.linspace(-2.0, 2.0, n)
    yellow_xs = jnp.linspace(0.5, hl - 0.3, n)
    yellow_ys = jnp.linspace(-2.0, 2.0, n)

    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.stack([blue_xs, blue_ys], axis=-1), n),
        blue_orient=_pad(jnp.zeros(n), n),
        blue_active=_active(n),
        yellow_pos=_pad(jnp.stack([yellow_xs, yellow_ys], axis=-1), n),
        yellow_orient=_pad(jnp.full(n, jnp.pi), n),
        yellow_active=_active(n),
        max_steps=jnp.int32(18000),  # 5 min at 60fps
    )


def ball_placement(cfg: GrsaxConfig) -> ScenarioSetup:
    """19. Place ball at target position."""
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([[-1.0, 0.0]]), 1),
        blue_orient=_pad(jnp.array([0.0]), 1),
        blue_active=_active(1),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(600),
    )


def multi_robot_formation(cfg: GrsaxConfig) -> ScenarioSetup:
    """20. Maintain formation while moving."""
    return ScenarioSetup(
        ball_pos=jnp.array([0.0, 0.0, cfg.ball.radius]),
        ball_vel=jnp.zeros(3),
        blue_pos=_pad(jnp.array([
            [-1.0, 0.0],
            [-1.5, 1.0],
            [-1.5, -1.0],
            [-2.0, 0.5],
            [-2.0, -0.5],
        ]), 5),
        blue_orient=_pad(jnp.zeros(5), 5),
        blue_active=_active(5),
        yellow_pos=_pad(jnp.zeros((0, 2)), 0),
        yellow_orient=_pad(jnp.zeros(0), 0),
        yellow_active=_active(0),
        max_steps=jnp.int32(600),
    )


# ======================================================================
# Scenario registry
# ======================================================================

ALL_SCENARIOS = {
    "empty_field": empty_field,
    "shoot_on_goal": shoot_on_goal,
    "shoot_on_gk": shoot_on_gk,
    "penalty_kick": penalty_kick,
    "free_kick": free_kick,
    "corner_kick": corner_kick,
    "dribble_and_shoot": dribble_and_shoot,
    "passing_drill": passing_drill,
    "1v1_attack": attack_1v1,
    "2v1_attack": attack_2v1,
    "3v2_attack": attack_3v2,
    "goalkeeper_drill": goalkeeper_drill,
    "breakaway": breakaway,
    "defend_counter": defend_counter,
    "wall_defense": wall_defense,
    "kick_receiver": kick_receiver,
    "full_5v5": full_5v5,
    "full_11v11": full_11v11,
    "ball_placement": ball_placement,
    "multi_robot_formation": multi_robot_formation,
}


def get_scenario(name: str, cfg: GrsaxConfig | None = None) -> ScenarioSetup:
    """Get a scenario by name."""
    if cfg is None:
        cfg = make_config()
    return ALL_SCENARIOS[name](cfg)


def list_scenarios() -> list[str]:
    """List all available scenario names."""
    return list(ALL_SCENARIOS.keys())


def apply_scenario(
    cfg: GrsaxConfig,
    setup: ScenarioSetup,
) -> SimState:
    """Apply scenario setup to create a SimState."""
    from grsax.physics.state import make_ball_state, make_robot_state, make_sim_state

    ball = make_ball_state(pos=setup.ball_pos, vel=setup.ball_vel)
    blue = make_robot_state(
        n=MAX_ROBOTS_PER_TEAM,
        pos=setup.blue_pos,
        orientation=setup.blue_orient,
        active=setup.blue_active,
    )
    yellow = make_robot_state(
        n=MAX_ROBOTS_PER_TEAM,
        pos=setup.yellow_pos,
        orientation=setup.yellow_orient,
        active=setup.yellow_active,
    )
    return make_sim_state(ball=ball, blue=blue, yellow=yellow)
