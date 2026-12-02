"""Forward kinematics for the H2 dual arm (pinocchio, IK-free).

Adapted from ``Omega-Infra/hal/arm/deploy/robot_control/robot_arm_ik.py``
(H2_ArmIK). Only FK is needed at policy-server cold start: the dataset's
``dual_arm.act.arm_ee_pose`` channel is ``[left xyz+quat(xyzw), right xyz+quat]``
(14-D, robot frame, EE = wrist_yaw + [0.05, 0, 0]), which we reconstruct from
the 14 arm joint angles in ``dual_arm.obs.arm_joint_pos``.

Head / hand joints are position-controlled, so their action values equal the
measured joint positions; ``state_to_action`` fills those directly from state.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Same lock list as H2_ArmIK: everything except the 2x7 arm joints.
_JOINTS_TO_LOCK = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
]
# Input order of the 14-D arm vector: left arm 7 then right arm 7.
_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
_EE_OFFSET_X = 0.05  # matches the L_ee / R_ee frames added by H2_ArmIK

_URDF_CANDIDATES = [
    os.environ.get("H2_URDF_DIR", ""),
    str(Path(__file__).resolve().parents[2] / "Omega-Infra" / "assets" / "h2"),
    "/home/yu/yu_workspace/Omega-Infra/assets/h2",
    "/root/Omega-Infra/assets/h2",
]


def _find_urdf_dir() -> Path:
    for cand in _URDF_CANDIDATES:
        if cand and (Path(cand) / "H2.urdf").is_file():
            return Path(cand)
    raise FileNotFoundError(
        "H2.urdf not found; set H2_URDF_DIR to the directory containing H2.urdf"
    )


class H2ArmFK:
    """EE-pose FK for the H2 arms (14 joints -> two 4x4 poses)."""

    def __init__(self, urdf_dir: str | os.PathLike | None = None):
        import pinocchio as pin

        self._pin = pin
        urdf_dir = Path(urdf_dir) if urdf_dir is not None else _find_urdf_dir()
        self.robot = pin.RobotWrapper.BuildFromURDF(
            str(urdf_dir / "H2.urdf"), str(urdf_dir)
        )
        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=_JOINTS_TO_LOCK,
            reference_configuration=np.zeros(self.robot.model.nq),
        )
        model = self.reduced_robot.model

        def _add_ee_frame(name: str, joint_name: str):
            placement = pin.SE3(np.eye(3), np.array([_EE_OFFSET_X, 0, 0]).T)
            parent_joint = model.getJointId(joint_name)
            try:
                # Newer pinocchio requires an explicit parent_frame id.
                model.addFrame(
                    pin.Frame(
                        name,
                        parent_joint,
                        model.getFrameId("universe"),
                        placement,
                        pin.FrameType.OP_FRAME,
                    )
                )
            except Exception:
                # Older pinocchio: (name, parent_joint, placement, type)
                model.addFrame(
                    pin.Frame(name, parent_joint, placement, pin.FrameType.OP_FRAME)
                )

        _add_ee_frame("L_ee", "left_wrist_yaw_joint")
        _add_ee_frame("R_ee", "right_wrist_yaw_joint")
        # buildReducedRobot created data before the EE frames existed.
        self.reduced_robot.data = model.createData()

        self.L_ee_id = model.getFrameId("L_ee")
        self.R_ee_id = model.getFrameId("R_ee")

        if model.nq != 14:
            raise ValueError(
                f"reduced H2 model must have 14 arm joints, got nq={model.nq}"
            )
        # Map the input [left7, right7] order onto the model's q order by name.
        self._q_index = np.array(
            [model.idx_qs[model.getJointId(name)] for name in _ARM_JOINT_NAMES],
            dtype=np.int64,
        )

    def fk(self, arm_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """14 arm joint angles -> (left_ee 4x4, right_ee 4x4)."""
        pin = self._pin
        q = np.zeros(self.reduced_robot.model.nq)
        values = np.asarray(arm_q, dtype=float).reshape(-1)
        if values.size != 14:
            raise ValueError(f"expected 14 arm joint angles, got {values.size}")
        q[self._q_index] = values
        pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q)
        data = self.reduced_robot.data
        return data.oMf[self.L_ee_id].homogeneous.copy(), data.oMf[self.R_ee_id].homogeneous.copy()

    def ee_pose_14(self, arm_q: np.ndarray) -> np.ndarray:
        """14 arm joint angles -> 14-D arm_ee_pose (xyz + quat xyzw, per arm)."""
        pin = self._pin
        tl, tr = self.fk(arm_q)
        ql = pin.Quaternion(tl[:3, :3]).coeffs()  # xyzw
        qr = pin.Quaternion(tr[:3, :3]).coeffs()
        return np.concatenate([tl[:3, 3], ql, tr[:3, 3], qr]).astype(np.float64)

    def state_to_action(self, state: np.ndarray) -> np.ndarray:
        """60-D OBS_FIELDS state -> 60-D ACTION_FIELDS action approximation.

        Layout (policy_server contract):
            state: arm_joint_pos(14), head_joint_pos(2), left_hand(22), right_hand(22)
            action: arm_ee_pose(14),  head_joint_pos(2), left_hand(22), right_hand(22)
        Head/hand actions mirror the measured joint positions (position control);
        arm EE pose comes from FK.
        """
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.size < 60:
            raise ValueError(f"expected >=60 state dims, got {state.size}")
        arm_ee = self.ee_pose_14(state[:14])
        return np.concatenate([arm_ee, state[14:60]]).astype(np.float64)