"""Independent scalar checks for the URDF geometry equivalence gate."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinematic_calib import geometry_postprocess as geometry


def _pose(xyz, rpy):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    pose[:3, 3] = xyz
    return pose


def _scalar_errors(reference, selected, axes, joints):
    """Original per-row matrix order, including fixed and intermediate links."""
    position, orientation = [], []
    for row in joints:
        expected = actual = np.eye(4)
        angles = iter(row)
        distances, rotations = [], []
        for first, second, axis in zip(reference, selected, axes, strict=True):
            expected = expected @ first
            actual = actual @ second
            if axis is not None:
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis * next(angles)).as_matrix()
                expected = expected @ motion
                actual = actual @ motion
            delta = np.linalg.inv(expected) @ actual
            distances.append(np.linalg.norm(delta[:3, 3]))
            rotations.append(
                np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec())
            )
        position.append(distances)
        orientation.append(rotations)
    return {
        "fk_all_links_position_max_m": np.max(position),
        "fk_all_links_orientation_max_rad": np.max(orientation),
        "fk_end_effector_position_max_m": np.max(np.asarray(position)[:, -1]),
        "fk_end_effector_orientation_max_rad": np.max(np.asarray(orientation)[:, -1]),
    }


@pytest.mark.parametrize("count", [None, 1, 29, 513])
def test_verification_matches_scalar_prefixes(tmp_path, monkeypatch, count):
    # Keep the independent scalar reference cheap. A separate test exercises
    # the full verification population and observes the actual batch sizes.
    monkeypatch.setattr(geometry, "_FK_VERIFICATION_RANDOM_SAMPLES", 17)
    urdf = tmp_path / "chain.urdf"
    urdf.write_text(
        """<robot name="test">
        <joint name="mount" type="fixed"><parent link="base"/><child link="a"/>
          <origin xyz="0 0 0.2" rpy="0.1 0 0"/></joint>
        <joint name="J1" type="continuous"><parent link="a"/><child link="b"/>
          <origin xyz="0.5 0 0"/><axis xyz="1 -2 3"/></joint>
        <joint name="spacer" type="fixed"><parent link="b"/><child link="c"/>
          <origin xyz="0 0.3 0" rpy="0 0.25 0"/></joint>
        <joint name="J2" type="revolute"><parent link="c"/><child link="d"/>
          <axis xyz="0 1 0"/></joint>
        <joint name="tool" type="fixed"><parent link="d"/><child link="ee"/>
          <origin xyz="0 0 0.15"/></joint>
        </robot>"""
    )
    nominal = [
        _pose([0, 0, 0.2], [0.1, 0, 0]),
        _pose([0.5, 0, 0], [0, 0, 0]),
        _pose([0, 0.3, 0], [0, 0.25, 0]),
        np.eye(4),
        _pose([0, 0, 0.15], [0, 0, 0]),
    ]
    axes = [None, np.array([1, -2, 3]) / np.sqrt(14), None, np.array([0, 1, 0]), None]
    definitions = [
        {"name": "base-a", "xyz": [0, 0, 0.201], "rpy": [0.1, 0, 0]},
        {"name": "a-b", "xyz": [0.5, 0, 0], "rpy": [0.01, 0.02, 0.03]},
        {"name": "b-c", "xyz": [0, 0.31, 0], "rpy": [0, 0.25, 0]},
        {"name": "c-d", "xyz": [0, 0, 0], "rpy": [0, 0, 2 * np.pi]},
        {"name": "d-ee", "xyz": [0, 0, 0.151], "rpy": [0, np.pi - 1e-8, 0]},
    ]
    if count is None:
        joints = None
        samples = np.zeros((1, 2))
    else:
        joints = np.random.default_rng(42).uniform(-np.pi, np.pi, (count, 4))[::-1, ::2]
        joints[-1] = [-np.pi, 1e-14]
        joints.setflags(write=False)
        extra = np.random.default_rng(0).uniform(joints.min(0), joints.max(0), (17, 2))
        samples = np.vstack([joints, extra])

    processed, report = geometry.postprocess_urdf_definitions(definitions, urdf, joints)
    selected = [_pose(item["xyz"], item["rpy"]) for item in processed]
    solver = [_pose(item["xyz"], item["rpy"]) for item in definitions]
    for key, reference in (
        ("equivalence_verification", solver),
        ("nominal_urdf_comparison", nominal),
    ):
        comparison = report[key]
        assert comparison["total_samples"] == len(samples)
        assert comparison["dataset_samples"] == (count or 0)
        assert comparison["random_samples"] == (0 if count is None else 17)
        assert comparison["random_seed"] == (None if count is None else 0)
        for field, value in _scalar_errors(reference, selected, axes, samples).items():
            assert comparison[field] == pytest.approx(value, rel=1e-13, abs=1e-25)


def test_verification_bounds_batches_and_checks_intermediate_links(
    tmp_path, monkeypatch
):
    urdf = tmp_path / "parallel.urdf"
    urdf.write_text(
        """<robot name="test">
        <joint name="J1" type="revolute"><parent link="a"/><child link="b"/>
          <axis xyz="0 0 1"/></joint>
        <joint name="tool" type="fixed"><parent link="b"/><child link="c"/></joint>
        </robot>"""
    )
    definitions = [
        {"name": "a-b", "xyz": [0, 0, 0.02], "rpy": [0, 0, 0]},
        {"name": "b-c", "xyz": [0, 0, -0.02], "rpy": [0, 0, 0]},
    ]
    inverse = np.linalg.inv
    batches = []

    def tracked_inverse(matrices):
        if matrices.ndim == 3:
            batches.append(len(matrices))
        return inverse(matrices)

    monkeypatch.setattr(np.linalg, "inv", tracked_inverse)
    joints = np.linspace(-2.0, 2.0, 1025)[:, None]
    _, report = geometry.postprocess_urdf_definitions(definitions, urdf, joints)
    comparison = report["nominal_urdf_comparison"]
    assert comparison["fk_all_links_position_max_m"] == pytest.approx(0.02)
    assert comparison["fk_end_effector_position_max_m"] < 1e-15
    assert comparison["total_samples"] == 3073
    assert sum(batches) == 2 * len(definitions) * 3073
    assert 1 < max(batches) <= 1024


def test_right_angle_snap_falls_back_if_tool_position_moves(tmp_path):
    urdf = tmp_path / "lever.urdf"
    urdf.write_text(
        """<robot name="test">
        <joint name="J1" type="revolute"><parent link="a"/><child link="b"/>
          <axis xyz="0 0 1"/></joint>
        <joint name="tool" type="fixed"><parent link="b"/><child link="c"/>
          <origin xyz="1 0 0"/></joint>
        </robot>"""
    )
    definitions = [
        {"name": "a-b", "xyz": [0, 0, 0], "rpy": [0, 0, 4e-11]},
        {"name": "b-c", "xyz": [1, 0, 0], "rpy": [0, 0, 0]},
    ]
    processed, report = geometry.postprocess_urdf_definitions(
        definitions, urdf, np.array([[0.0], [1.0]])
    )
    assert processed == definitions
    verification = report["equivalence_verification"]
    assert verification["rpy_normalization_fallback"]
    assert verification["fk_all_links_position_max_m"] < 1e-15
    assert report["nominal_urdf_comparison"]["fk_end_effector_position_max_m"] > 1e-12


@pytest.mark.parametrize("count", [1, 32])
def test_allocation_reuses_fixed_inputs_but_updates_candidate(monkeypatch, count):
    positions = np.linspace(-np.pi, np.pi, count)[:, None]
    axis = np.array([0.0, 0.0, 1.0])
    mount = _pose([0.1, -0.1, 0.2], [0.2, 0.4, 0.1])
    raw = [mount, np.eye(4)]
    residuals = geometry._allocation_residuals(raw, [axis, None], [0, None], positions)

    def unexpected_call(*args, **kwargs):
        pytest.fail("fixed joint motions and target inverses should be reused")

    monkeypatch.setattr(geometry, "_joint_motions", unexpected_call)
    monkeypatch.setattr(np.linalg, "inv", unexpected_call)
    # A correction before the rotating joint is expressed in the raw EE frame.
    for scale in (1.0, -0.5):
        offset = np.array([0.03, 0.01, -0.02]) * scale
        rotvec = np.array([0.01, -0.02, 0.03]) * scale
        correction = np.eye(4)
        correction[:3, 3] = offset
        correction[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
        actual = residuals([mount @ correction, np.eye(4)])
        inverse_motion = Rotation.from_rotvec(-positions * axis)
        expected = np.column_stack(
            (inverse_motion.apply(offset), inverse_motion.apply(rotvec))
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


def test_svd_rejection_recomputes_both_reports_after_fallback(tmp_path, monkeypatch):
    urdf = tmp_path / "one.urdf"
    urdf.write_text(
        """<robot name="test">
        <joint name="J" type="revolute"><parent link="a"/><child link="b"/>
          <axis xyz="0 0 1"/></joint></robot>"""
    )
    definitions = [{"name": "a-b", "xyz": [0, 0, 0.02], "rpy": [0, 0, 0]}]

    def invalid_allocation(*args, **kwargs):
        return [_pose([0, 0, 0.03], [0, 0, 0])], {"attempted": True, "accepted": True}

    monkeypatch.setattr(geometry, "_allocate_svd_nominal_gauge", invalid_allocation)
    processed, report = geometry.postprocess_urdf_definitions(
        definitions, urdf, [[0.1], [1.2]], enable_svd_gauge_allocation=True
    )
    assert processed == definitions
    assert not report["allocation"]["accepted"]
    assert report["allocation"]["fallback_to_raw_solver"]
    assert report["selected_parameter_source"] == "raw_solver"
    verification = report["equivalence_verification"]
    assert not verification["rpy_normalization_fallback"]
    assert verification["fk_end_effector_position_max_m"] < 1e-15
    nominal = report["nominal_urdf_comparison"]
    assert nominal["fk_end_effector_position_max_m"] == pytest.approx(0.02)
