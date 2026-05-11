"""Custom actuators.

* :class:`DelayedImplicitActuator` — implicit (PhysX-PD) actuator with command delay.
* :class:`ActuatorNetLSTMWalker` — per-joint stateless LSTM actuator network with
  DC-motor BEMF clipping, optional 4-bar linkage angle-dependent torque LUT, and
  command delay. Ported from Walker_isaaclab5.1 / isaaclab_walker.

Note on LSTM hidden state (the critical detail vs. NVIDIA's
:class:`isaaclab.actuators.ActuatorNetLSTM`): the P73 LSTMs were trained with
``state=None`` per forward pass (h, c reinitialised to zero each call), so the
network behaves as a stateless 1-tick mapper from ``(pos_err, vel) -> torque``.
We therefore do **not** allocate persistent hidden/cell buffers and pass
``state=None`` on every physics step. Persisting hidden state across steps would
put the LSTM in a regime it was never trained on.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import MISSING
from pathlib import Path

import torch

from isaaclab.actuators import DCMotorCfg, ImplicitActuator, ImplicitActuatorCfg
from isaaclab.actuators.actuator_pd import DCMotor, IdealPDActuator
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.assets import read_file
from isaaclab.utils.types import ArticulationActions

from whole_body_tracking.robots.torque_lut import AnkleTorqueLUT, KneeTorqueLUT


class DelayedImplicitActuator(ImplicitActuator):
    """Ideal PD actuator with delayed command application.

    This class extends the :class:`IdealPDActuator` class by adding a delay to the actuator commands. The delay
    is implemented using a circular buffer that stores the actuator commands for a certain number of physics steps.
    The most recent actuation value is pushed to the buffer at every physics step, but the final actuation value
    applied to the simulation is lagged by a certain number of physics steps.

    The amount of time lag is configurable and can be set to a random value between the minimum and maximum time
    lag bounds at every reset. The minimum and maximum time lag values are set in the configuration instance passed
    to the class.
    """

    cfg: DelayedImplicitActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        # set delays
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        # reset buffers
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = DelayedImplicitActuator
    """Minimum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""
    min_delay: int = 0
    max_delay: int = 0


class ActuatorNetLSTMWalker(DCMotor):
    """Per-joint stateless LSTM actuator with DC-motor BEMF clipping, LUT, and command delay.

    Inheritance: ``ActuatorBase -> IdealPDActuator -> DCMotor -> ActuatorNetLSTMWalker``.
    Mirrors NVIDIA's :class:`isaaclab.actuators.ActuatorNetLSTM` (also a direct
    subclass of :class:`DCMotor`) and inherits its DC-motor behaviour, with these
    differences:

    * Per-joint TorchScript networks (a Python loop instead of one batched
      forward pass) — joints have distinct motor dynamics.
    * **Stateless LSTM** — each forward pass receives ``state=None`` so h, c are
      reinitialised to zero every physics step, matching how the LSTMs were
      trained / evaluated (see actuator_net/utils.py ``LSTMModel.forward``).
    * Angle-dependent torque LUT for knee/ankle replaces the static
      ``effort_limit`` inside the BEMF clipping step (4-bar linkage geometry).
    * Command delay buffers (positions / velocities / efforts) so the LSTM input
      distribution matches its training-time delay.
    * Output torque is multiplied by ``torque_scale`` (training applied
      ``torque_scaling=0.01`` so raw outputs are 1/100 of physical Nm).
    """

    cfg: ActuatorNetLSTMWalkerCfg

    def __init__(self, cfg: ActuatorNetLSTMWalkerCfg, *args, **kwargs):
        # ``DCMotor.__init__`` reads ``cfg.saturation_effort`` raw and uses it
        # directly in tensor arithmetic, so it crashes when the user passes a
        # per-joint dict (the standard pattern for ``effort_limit`` etc.). To
        # keep dict-based per-joint configuration we skip ``DCMotor.__init__``,
        # call the grandparent ``IdealPDActuator.__init__`` directly, then
        # replicate the DCMotor setup manually with proper joint-parameter
        # parsing for ``saturation_effort``.
        IdealPDActuator.__init__(self, cfg, *args, **kwargs)

        if cfg.saturation_effort is None:
            raise ValueError("saturation_effort must be provided for ActuatorNetLSTMWalkerCfg.")
        if cfg.velocity_limit is None and cfg.velocity_limit_sim is None:
            raise ValueError("velocity_limit (or velocity_limit_sim) must be provided.")

        self._saturation_effort = self._parse_joint_parameter(cfg.saturation_effort, torch.inf)
        self._vel_at_effort_lim = self.velocity_limit * (1 + self.effort_limit / self._saturation_effort)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._zeros_effort = torch.zeros_like(self.computed_effort)

        # Command delay buffers (mirrors DelayedPDActuator).
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

        # Angle-dependent torque LUT (4-bar linkage joint-side compensation).
        self._use_lut = cfg.torque_lut_dir is not None
        if self._use_lut:
            lut_dir = Path(cfg.torque_lut_dir)
            self._knee_lut_L = KneeTorqueLUT(str(lut_dir / "L_knee_lut_new.csv"), device=self._device)
            self._knee_lut_R = KneeTorqueLUT(str(lut_dir / "R_knee_lut_new.csv"), device=self._device)
            self._ankle_lut_L = AnkleTorqueLUT(str(lut_dir / "L_ankle_lut_new.csv"), device=self._device)
            self._ankle_lut_R = AnkleTorqueLUT(str(lut_dir / "R_ankle_lut_new.csv"), device=self._device)

            name_to_idx = {name: i for i, name in enumerate(self.joint_names)}
            self._lut_knee_L = name_to_idx["L_Knee_Joint"]
            self._lut_knee_R = name_to_idx["R_Knee_Joint"]
            self._lut_ankle_pitch_L = name_to_idx["L_AnklePitch_Joint"]
            self._lut_ankle_roll_L = name_to_idx["L_AnkleRoll_Joint"]
            self._lut_ankle_pitch_R = name_to_idx["R_AnklePitch_Joint"]
            self._lut_ankle_roll_R = name_to_idx["R_AnkleRoll_Joint"]

        # Optional per-step motor strength randomization.
        self._motor_scale_range = cfg.rand_motor_scale_range
        self.motor_strength_scale = torch.ones(self._num_envs, self.num_joints, device=self._device)

        # Per-joint LSTM networks.
        net_dir = Path(cfg.network_dir) if cfg.network_dir else None
        net_paths: list[str] = []
        for jn in self.joint_names:
            rel = cfg.network_files.get(jn)
            if rel is None:
                raise ValueError(
                    f"ActuatorNetLSTMWalker: no network_file specified for joint '{jn}'. "
                    f"Keys in network_files: {list(cfg.network_files.keys())}"
                )
            path = rel if os.path.isabs(rel) else (str(net_dir / rel) if net_dir else rel)
            net_paths.append(path)

        networks: list[torch.nn.Module] = []
        for path in net_paths:
            file_bytes = read_file(path)
            net = torch.jit.load(file_bytes, map_location=self._device).eval()
            networks.append(net)
        self.networks = torch.nn.ModuleList(networks)

        # Sanity-check that all networks share the same LSTM architecture.
        first_lstm_sd = networks[0].lstm.state_dict()
        num_layers = len(first_lstm_sd) // 4
        hidden_dim = first_lstm_sd["weight_hh_l0"].shape[1]
        for j, net in enumerate(networks):
            sd = net.lstm.state_dict()
            if len(sd) // 4 != num_layers or sd["weight_hh_l0"].shape[1] != hidden_dim:
                raise ValueError(
                    f"Network for joint '{self.joint_names[j]}' has mismatched LSTM "
                    f"architecture (expected layers={num_layers}, hidden={hidden_dim})"
                )

        self._torque_scale = float(cfg.torque_scale)

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)

        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

        # No LSTM hidden state to reset — see module docstring: networks are
        # called with state=None each tick to match their stateless training.

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # Cache joint vel for BEMF clipping.
        self._joint_vel[:] = joint_vel

        # 1) Apply command delay (positions / velocities / efforts).
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)

        # 2) Per-joint LSTM inference. Pass state=None each call so h, c are
        #    reinitialised to zero on every forward pass.
        pos_err = control_action.joint_positions - joint_pos
        torques = torch.empty_like(pos_err)
        with torch.inference_mode():
            for j, net in enumerate(self.networks):
                x = torch.stack([pos_err[:, j], joint_vel[:, j]], dim=-1).unsqueeze(1)
                out, _ = net(x, None)
                torques[:, j] = out.squeeze(-1)

        # 3) Recover Nm from training-time scaled output.
        self.computed_effort = torques * self._torque_scale

        # 4) Decide effective per-joint effort_limit (LUT-aware) and apply
        #    DC-motor torque-speed (BEMF) clipping.
        if self._use_lut:
            eff_lim = self.effort_limit.clone()
            eff_lim[:, self._lut_knee_L] = self._knee_lut_L.query(joint_pos[:, self._lut_knee_L])
            eff_lim[:, self._lut_knee_R] = self._knee_lut_R.query(joint_pos[:, self._lut_knee_R])
            lp_L, lr_L = self._ankle_lut_L.query(
                joint_pos[:, self._lut_ankle_pitch_L], joint_pos[:, self._lut_ankle_roll_L]
            )
            eff_lim[:, self._lut_ankle_pitch_L] = lp_L
            eff_lim[:, self._lut_ankle_roll_L] = lr_L
            lp_R, lr_R = self._ankle_lut_R.query(
                joint_pos[:, self._lut_ankle_pitch_R], joint_pos[:, self._lut_ankle_roll_R]
            )
            eff_lim[:, self._lut_ankle_pitch_R] = lp_R
            eff_lim[:, self._lut_ankle_roll_R] = lr_R
        else:
            eff_lim = self.effort_limit

        clipped_vel = torch.clip(self._joint_vel, min=-self._vel_at_effort_lim, max=self._vel_at_effort_lim)
        ts_top = self._saturation_effort * (1.0 - clipped_vel / self.velocity_limit)
        ts_bot = self._saturation_effort * (-1.0 - clipped_vel / self.velocity_limit)
        max_effort = torch.clip(ts_top, max=eff_lim)
        min_effort = torch.clip(ts_bot, min=-eff_lim)
        self.applied_effort = torch.clip(self.computed_effort, min=min_effort, max=max_effort)

        # 5) Optional per-step motor strength randomization.
        if self._motor_scale_range is not None:
            self.motor_strength_scale.uniform_(self._motor_scale_range[0], self._motor_scale_range[1])
            self.applied_effort = self.applied_effort * self.motor_strength_scale

        # Write back as explicit effort command (PhysX skips its own PD).
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class ActuatorNetLSTMWalkerCfg(DCMotorCfg):
    """Configuration for :class:`ActuatorNetLSTMWalker`."""

    class_type: type = ActuatorNetLSTMWalker

    # The network replaces PD — stiffness/damping are unused.
    stiffness = None
    damping = None

    network_files: dict[str, str] = MISSING
    """Mapping ``{joint_name: lstm_pt_path}``. Keys must be exact joint names
    (not regex) and must cover every joint the actuator manages. Values can be
    absolute paths, or relative paths resolved against :attr:`network_dir`.
    """

    network_dir: str | None = None
    """Base directory for relative entries in :attr:`network_files`."""

    torque_scale: float = 100.0
    """Scalar multiplier applied to the network output before clipping. Default
    100.0 undoes the ``torque_scaling=0.01`` factor used during training.
    """

    torque_lut_dir: str | None = None
    """Path to directory containing torque LUT CSVs (knee/ankle). ``None``
    disables angle-dependent limits and falls back to static ``effort_limit``.
    """

    min_delay: int = 0
    max_delay: int = 0

    rand_motor_scale_range: tuple[float, float] | None = None
    """Uniform range ``(low, high)`` for per-step motor strength randomization.
    ``None`` disables this term.
    """
