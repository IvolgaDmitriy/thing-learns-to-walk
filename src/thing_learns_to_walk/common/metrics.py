# SPDX-License-Identifier: MIT
"""True per-step motion metrics, independent of nominal episode duration."""


def locomotion_metric(env, quantity):
    from thing_learns_to_walk.tasks.baseline.mdp import walking_velocity

    robot = env.scene["robot"].data
    command = env.command_manager.get_command("twist")
    velocity = walking_velocity(env)
    if quantity == "xy_error_m_s":
        return (velocity[:, :2] - command[:, :2]).norm(dim=-1)
    if quantity == "yaw_error_rad_s":
        return (velocity[:, 2] - command[:, 2]).abs()
    if quantity == "joint_speed_rms_rad_s":
        return robot.joint_vel.square().mean(dim=-1).sqrt()
    if quantity == "speed_xy_m_s":
        return velocity[:, :2].norm(dim=-1)
    if quantity == "commanded_speed_m_s":
        return command[:, :2].norm(dim=-1)
    if quantity == "progress_m_s":
        direction = command[:, :2] / command[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return (velocity[:, :2] * direction).sum(-1)
    if quantity == "dr_level":
        return env.randomization_state.levels
    if quantity == "nominal_fraction":
        return (env.randomization_state.levels == 0).float()
    raise ValueError(f"Unknown locomotion metric: {quantity}")
