"""Pure-NumPy FLAME 5-joint Linear Blend Skinning (LBS) and joint helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

JOINT_ROOT = 0
JOINT_NECK = 1
JOINT_JAW = 2
JOINT_LEFT_EYE = 3
JOINT_RIGHT_EYE = 4

JOINT_NAMES = ("root", "neck", "jaw", "left_eye", "right_eye")


def rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors (..., 3) in radians into rotation matrices (..., 3, 3)."""
    aa = np.asarray(axis_angle, dtype=np.float64)
    orig_shape = aa.shape[:-1]
    flat = aa.reshape(-1, 3)
    n = len(flat)

    theta = np.linalg.norm(flat, axis=1, keepdims=True)
    safe_theta = np.where(theta >= 1e-8, theta, 1.0)
    k = np.where(theta >= 1e-8, flat / safe_theta, flat)

    zeros = np.zeros(n, dtype=np.float64)
    K = np.stack(
        [
            np.stack([zeros, -k[:, 2], k[:, 1]], axis=1),
            np.stack([k[:, 2], zeros, -k[:, 0]], axis=1),
            np.stack([-k[:, 1], k[:, 0], zeros], axis=1),
        ],
        axis=1,
    )

    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    sin_t = np.sin(theta)[:, :, None]
    cos_t = np.cos(theta)[:, :, None]
    R_rot = eye + sin_t * K + (1.0 - cos_t) * (K @ K)

    # First-order exact Taylor expansion when theta < 1e-8 avoids 0/0 NaNs
    R_small = eye + K
    use_small = (theta[:, 0] < 1e-8)[:, None, None]
    R = np.where(use_small, R_small, R_rot)
    return R.reshape(*orig_shape, 3, 3)


def compute_joints(verts: np.ndarray, j_regressor: np.ndarray) -> np.ndarray:
    """Compute the 5 FLAME joint centers (5, 3) from current 5k mesh vertices."""
    v = np.asarray(verts, dtype=np.float64)
    j_reg = np.asarray(j_regressor, dtype=np.float64)
    return j_reg @ v


def rotate_points_about_joint(
    points: np.ndarray,
    joint_center: np.ndarray,
    axis_angle: Sequence[float],
) -> np.ndarray:
    """Rotate arbitrary 3D points rigidly around a joint pivot using axis-angle (rad)."""
    pts = np.asarray(points, dtype=np.float64)
    c = np.asarray(joint_center, dtype=np.float64).reshape(1, 3)
    R = rodrigues(np.asarray(axis_angle, dtype=np.float64))
    return c + (pts - c) @ R.T


def apply_flame_lbs(
    verts: np.ndarray,
    flame_data: Dict[str, Any],
    root_pose: Sequence[float] = (0.0, 0.0, 0.0),
    neck_pose: Sequence[float] = (0.0, 0.0, 0.0),
    jaw_pose: Sequence[float] = (0.0, 0.0, 0.0),
    left_eye_pose: Sequence[float] = (0.0, 0.0, 0.0),
    right_eye_pose: Sequence[float] = (0.0, 0.0, 0.0),
    pose_scale: Optional[float] = None,
    use_posedirs: bool = True,
) -> np.ndarray:
    """Pose 5k FLAME vertices using J_regressor, kintree_table, weights, and lrotmin posedirs.

    Preserves exact rest pose when all axis-angle vectors are zero.
    """
    v_rest = np.asarray(verts, dtype=np.float64)
    pose_aa = np.asarray(
        [root_pose, neck_pose, jaw_pose, left_eye_pose, right_eye_pose],
        dtype=np.float64,
    )
    if float(np.max(np.abs(pose_aa))) < 1e-12:
        return v_rest.copy()

    j_reg = np.asarray(flame_data["J_regressor"], dtype=np.float64)
    weights = np.asarray(flame_data["weights"], dtype=np.float64)
    kintree = np.asarray(flame_data["kintree_table"], dtype=np.int64)

    J = compute_joints(v_rest, j_reg)
    R = rodrigues(pose_aa)  # (5, 3, 3)

    if use_posedirs and "posedirs" in flame_data:
        posedirs = np.asarray(flame_data["posedirs"], dtype=np.float64)
        scale = float(flame_data.get("neutral_scale", 1.0) if pose_scale is None else pose_scale)
        pose_feat = (R[1:] - np.eye(3, dtype=np.float64)).reshape(-1)
        v_posed = v_rest + (posedirs @ pose_feat) * scale
    else:
        v_posed = v_rest

    n_joints = J.shape[0]
    G = np.zeros((n_joints, 4, 4), dtype=np.float64)
    G[:, 3, 3] = 1.0

    # Forward kinematics along FLAME kinematic tree
    G[0, :3, :3] = R[0]
    G[0, :3, 3] = J[0]
    for j_idx in range(1, n_joints):
        parent = int(kintree[0, j_idx])
        local_mat = np.eye(4, dtype=np.float64)
        local_mat[:3, :3] = R[j_idx]
        local_mat[:3, 3] = J[j_idx] - J[parent]
        G[j_idx] = G[parent] @ local_mat

    # Convert to relative skinning transforms (T_j * [J_j, 1]^T = G_j * [0, 1]^T)
    T = G.copy()
    T[:, :3, 3] = G[:, :3, 3] - np.einsum("jab,jb->ja", G[:, :3, :3], J)

    T_vert = np.einsum("vj,jab->vab", weights, T)
    v_out = np.einsum("vab,vb->va", T_vert[:, :3, :3], v_posed) + T_vert[:, :3, 3]
    return v_out
