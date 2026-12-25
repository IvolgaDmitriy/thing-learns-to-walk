"""Uniform joint-space PD gains for the Hand 2 position drives."""

from functools import partial

from .baseline.robot import floating_hand_spec


def uniform_pd_hand_spec(*, kp, kd, payload_mass, friction, hand_side="right", total_mass_kg=None):
    build = floating_hand_spec
    if total_mass_kg is not None:
        from .ok.robot import scaled_hand_spec

        build = partial(scaled_hand_spec, total_mass_kg=total_mass_kg)
    spec = build(hand_side=hand_side, payload_mass=payload_mass, friction=friction)
    for actuator in spec.actuators:
        actuator.gainprm[0] = kp
        actuator.biasprm[1:3] = (-kp, -kd)
    return spec


def set_uniform_pd_gains(cfg, *, kp, kd, preserve_stance_preload=False):
    robot = cfg.scene.entities["robot"]
    if preserve_stance_preload:
        # Keep the original holding torque at the settled pose: tau = kp * (target - q).
        targets = robot.init_state.joint_pos
        reference = cfg.events["reset"].params["reference"]["joint_pos"]
        settled = dict(zip(targets, reference, strict=True))
        baseline_spec = robot.spec_fn()
        for actuator in baseline_spec.actuators:
            name = actuator.target
            torque = actuator.gainprm[0] * (targets[name] - settled[name])
            targets[name] = float(settled[name] + torque / kp)
    params = dict(robot.spec_fn.keywords)
    del params["stiffness_scale"]
    robot.spec_fn = partial(uniform_pd_hand_spec, **params, kp=kp, kd=kd)
