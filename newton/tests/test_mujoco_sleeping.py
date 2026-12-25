# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for optional MuJoCo Warp sleeping support."""

import unittest

import numpy as np
import warp as wp

import newton
from newton import ModelFlags
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


def _build_sleep_model(world_count: int = 1, *, register_custom_attributes: bool = False) -> newton.Model:
    """Build identical unactuated one-DOF trees that can become inactive."""
    template = newton.ModelBuilder()
    if register_custom_attributes:
        SolverMuJoCo.register_custom_attributes(template)
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_revolute(parent=-1, child=body, axis=(0.0, 0.0, 1.0))
    template.add_articulation([joint])

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    if register_custom_attributes:
        SolverMuJoCo.register_custom_attributes(builder)
    for i in range(world_count):
        builder.add_world(template, xform=wp.transform((float(i), 0.0, 0.0), wp.quat_identity()))
    return builder.finalize()


def _build_contact_wake_model() -> newton.Model:
    """Build two unactuated free spheres in one zero-gravity world."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for x in (0.0, -0.35):
        body = builder.add_link(
            xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
        )
        builder.add_shape_sphere(body=body, radius=0.1)
        joints.append(builder.add_joint_free(child=body))
    for joint in joints:
        builder.add_articulation([joint])
    return builder.finalize()


def _build_mocap_descendant_model() -> newton.Model:
    """Build a fixed child under a fixed root exported as a mocap body."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    root_joint = builder.add_joint_fixed(parent=-1, child=root)
    child_joint = builder.add_joint_fixed(parent=root, child=child)
    builder.add_articulation([root_joint, child_joint])
    return builder.finalize()


def _build_imported_sleep_policy_model() -> newton.Model:
    """Import four trees covering MuJoCo's authored sleep policies."""
    mjcf = """
    <mujoco>
        <option sleep_tolerance="0.123">
            <flag sleep="enable"/>
        </option>
        <worldbody>
            <body name="auto" pos="-1.5 0 0" sleep="auto">
                <joint name="auto_joint" type="hinge"/>
                <geom type="sphere" size="0.1"/>
            </body>
            <body name="never" pos="-0.5 0 0" sleep="never">
                <joint name="never_joint" type="hinge"/>
                <geom type="sphere" size="0.1"/>
            </body>
            <body name="allowed" pos="0.5 0 0" sleep="allowed">
                <joint name="allowed_joint" type="hinge"/>
                <geom type="sphere" size="0.1"/>
            </body>
            <body name="init" pos="1.5 0 0" sleep="init">
                <joint name="init_joint" type="hinge"/>
                <geom type="sphere" size="0.1"/>
            </body>
        </worldbody>
    </mujoco>
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_mjcf(mjcf)
    return builder.finalize()


def _build_selective_wake_model() -> newton.Model:
    """Build one awake tree and two initially sleeping trees."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(builder)
    for policy in (
        SolverMuJoCo.SleepPolicy.AUTO,
        SolverMuJoCo.SleepPolicy.INIT,
        SolverMuJoCo.SleepPolicy.INIT,
    ):
        body = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:sleep_policy": policy},
        )
        joint = builder.add_joint_revolute(parent=-1, child=body, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([joint])
    return builder.finalize()


@requires(*MUJOCO_MODULES)
class TestMuJoCoSleeping(unittest.TestCase):
    def _make_sim(self, *, world_count: int = 1, **solver_kwargs):
        model = _build_sleep_model(world_count)
        solver = SolverMuJoCo(
            model,
            iterations=2,
            ls_iterations=2,
            disable_contacts=True,
            **solver_kwargs,
        )
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        self.collision_pipeline = newton.CollisionPipeline(model)
        contacts = self.collision_pipeline.contacts()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        return model, solver, state_0, state_1, control, contacts

    def _sleep_all(self, solver, state_0, state_1, control, contacts):
        for _ in range(20):
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
        return state_0, state_1

    def test_sleeping_disabled_by_default(self):
        model, solver, *_ = self._make_sim()
        sleep_bit = int(solver._mujoco.mjtEnableBit.mjENBL_SLEEP)

        self.assertFalse(solver.enable_sleeping)
        self.assertEqual(int(solver.mj_model.opt.enableflags) & sleep_bit, 0)
        self.assertEqual(solver.nvmax, model.joint_dof_count)

    def test_sleeping_configuration_reaches_mujoco_warp(self):
        _, solver, *_ = self._make_sim(enable_sleeping=True, nvmax=1, sleep_tolerance=0.025)
        sleep_bit = int(solver._mujoco.mjtEnableBit.mjENBL_SLEEP)

        self.assertNotEqual(int(solver.mj_model.opt.enableflags) & sleep_bit, 0)
        self.assertNotEqual(int(solver.mjw_model.opt.enableflags) & sleep_bit, 0)
        self.assertEqual(solver.nvmax, 1)
        self.assertAlmostEqual(float(solver.mjw_model.opt.sleep_tolerance.numpy()[0]), 0.025)

    def test_per_world_sleep_tolerance(self):
        model = _build_sleep_model(world_count=2, register_custom_attributes=True)
        # Two local worlds followed by the global world, which MuJoCo ignores.
        model.mujoco.sleep_tolerance.assign(np.array([0.01, 0.02, 0.5], dtype=np.float32))

        solver = SolverMuJoCo(model, enable_sleeping=True, nvmax=1, iterations=2, disable_contacts=True)

        np.testing.assert_allclose(solver.mjw_model.opt.sleep_tolerance.numpy(), [0.01, 0.02])

    def test_invalid_sleeping_configurations_fail_early(self):
        model = _build_sleep_model()

        with self.assertRaisesRegex(ValueError, "GPU backend"):
            SolverMuJoCo(model, enable_sleeping=True, use_mujoco_cpu=True)
        with self.assertRaisesRegex(ValueError, "contacts can wake"):
            SolverMuJoCo(model, enable_sleeping=True, use_mujoco_contacts=False)
        with self.assertRaisesRegex(ValueError, "solver='newton'"):
            SolverMuJoCo(model, enable_sleeping=True, solver="cg")
        with self.assertRaisesRegex(ValueError, "does not support integrator='rk4'"):
            SolverMuJoCo(model, enable_sleeping=True, integrator="rk4")
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            SolverMuJoCo(model, enable_sleeping=True, nvmax=2)
        with self.assertRaisesRegex(ValueError, "only supported when sleeping is enabled"):
            SolverMuJoCo(model, nvmax=0)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            SolverMuJoCo(model, enable_sleeping=True, sleep_tolerance=-1.0)

        multi_tree_model = _build_contact_wake_model()
        with self.assertRaisesRegex(ValueError, "initial state has 12 awake"):
            SolverMuJoCo(multi_tree_model, enable_sleeping=True, nvmax=6)

        custom_integrator_model = _build_sleep_model(register_custom_attributes=True)
        custom_integrator_model.mujoco.integrator.fill_(SolverMuJoCo._parse_integrator("rk4"))
        with self.assertRaisesRegex(ValueError, "does not support integrator='rk4'"):
            SolverMuJoCo(custom_integrator_model, enable_sleeping=True)

        no_island_model = _build_sleep_model(register_custom_attributes=True)
        no_island_model.mujoco.flag_island.fill_(False)
        no_island_model.mujoco.enable_sleeping.fill_(True)
        for enable_sleeping in (None, True):
            with self.subTest(enable_sleeping=enable_sleeping):
                with self.assertRaisesRegex(ValueError, "requires island detection"):
                    SolverMuJoCo(no_island_model, enable_sleeping=enable_sleeping)

    def test_invalid_per_world_sleep_tolerance_fails_early(self):
        model = _build_sleep_model(world_count=2, register_custom_attributes=True)
        model.mujoco.sleep_tolerance.assign(np.array([0.01, -1.0, 1.0e-3], dtype=np.float32))

        with self.assertRaisesRegex(ValueError, "got -1.0 at world 1"):
            SolverMuJoCo(model, enable_sleeping=True, nvmax=1)

        # MuJoCo ignores the final global-world entry, so it is not validated.
        model.mujoco.sleep_tolerance.assign(np.array([0.01, 0.02, -1.0], dtype=np.float32))
        SolverMuJoCo(model, enable_sleeping=True, nvmax=1)

    def test_parallel_world_sleeping_requires_matching_default_velocities(self):
        model = _build_sleep_model(world_count=2)
        joint_qd = model.joint_qd.numpy()
        joint_qd[1] = 0.25
        model.joint_qd.assign(joint_qd)

        with self.assertRaisesRegex(ValueError, "identical default joint velocities"):
            SolverMuJoCo(model, enable_sleeping=True, nvmax=1)

    def test_mjcf_sleep_configuration_enables_compact_initial_state(self):
        model = _build_imported_sleep_policy_model()
        sleep_policy = SolverMuJoCo.SleepPolicy

        self.assertTrue(bool(model.mujoco.enable_sleeping.numpy()[0]))
        # Options imported outside a world context belong to global world -1.
        self.assertAlmostEqual(float(model.mujoco.sleep_tolerance.numpy()[-1]), 0.123)
        np.testing.assert_array_equal(
            model.mujoco.sleep_policy.numpy(),
            [sleep_policy.AUTO, sleep_policy.NEVER, sleep_policy.ALLOWED, sleep_policy.INIT],
        )

        solver = SolverMuJoCo(model, nvmax=3, iterations=2, disable_contacts=True)
        mujoco_policy = solver._mujoco.mjtSleepPolicy

        self.assertTrue(solver.enable_sleeping)
        self.assertEqual(solver.nvmax, 3)
        np.testing.assert_array_equal(
            solver.mj_model.tree_sleep_policy,
            [
                mujoco_policy.mjSLEEP_AUTO_ALLOWED,
                mujoco_policy.mjSLEEP_NEVER,
                mujoco_policy.mjSLEEP_ALLOWED,
                mujoco_policy.mjSLEEP_INIT,
            ],
        )
        np.testing.assert_array_equal(
            solver.mjw_model.tree_sleep_policy.numpy(),
            [
                mujoco_policy.mjSLEEP_AUTO_ALLOWED,
                mujoco_policy.mjSLEEP_AUTO_NEVER,
                mujoco_policy.mjSLEEP_AUTO_ALLOWED,
                mujoco_policy.mjSLEEP_AUTO_ALLOWED,
            ],
        )
        np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy()[0] < 0, [True, True, True, False])
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 3)

    def test_constructor_can_disable_imported_sleep_flag(self):
        model = _build_imported_sleep_policy_model()
        solver = SolverMuJoCo(model, enable_sleeping=False, disable_contacts=True)
        sleep_bit = int(solver._mujoco.mjtEnableBit.mjENBL_SLEEP)

        self.assertFalse(solver.enable_sleeping)
        self.assertEqual(int(solver.mj_model.opt.enableflags) & sleep_bit, 0)

    def test_reset_restores_compact_initial_sleep_state(self):
        model = _build_imported_sleep_policy_model()
        solver = SolverMuJoCo(model, nvmax=3, iterations=2, disable_contacts=True)
        state = model.state()
        solver.mjw_data.overflow.fill_(64)

        solver._wake_sleeping_worlds()
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 4)

        solver.reset(state, flags=0)

        np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy()[0] < 0, [True, True, True, False])
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 3)
        np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [0])

    def test_preserving_sleep_on_forward_keeps_rest_and_wakes_edits(self):
        with wp.ScopedDevice("cuda:0"):
            model = _build_sleep_model(world_count=2)
            solver = SolverMuJoCo(model, enable_sleeping=True, iterations=2, disable_contacts=True)
            state = model.state()
            control = model.control()
            contacts = newton.CollisionPipeline(model).contacts()
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            for _ in range(20):
                solver.step(state, state, control, contacts, 0.002)

            np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])
            qpos = solver.mjw_data.qpos.numpy().copy()
            qvel = solver.mjw_data.qvel.numpy().copy()
            asleep = solver.mjw_data.tree_asleep.numpy().copy()
            solver.mjw_data.overflow.fill_(64)
            mask = wp.array([True, False, False], dtype=wp.bool, device=model.device)

            # An unchanged authored state is not a reason to wake a tree,
            # even when it fell asleep after model initialization.
            solver.reset(state, world_mask=mask, flags=0, preserve_sleep=True)
            np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])
            np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy(), asleep)
            np.testing.assert_array_equal(solver.mjw_data.qpos.numpy().view(np.uint8), qpos.view(np.uint8))
            np.testing.assert_array_equal(solver.mjw_data.qvel.numpy().view(np.uint8), qvel.view(np.uint8))
            np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [0, 64])

            # An edit wakes only its selected world; another sleeping world is
            # neither updated nor implicitly frozen.
            edited = state.joint_q.numpy()
            edited[:] = [0.2, 0.3]
            state.joint_q.assign(edited)
            solver.reset(state, world_mask=mask, flags=0, preserve_sleep=True)
            np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [1, 0])
            np.testing.assert_array_equal(solver.mjw_data.qpos.numpy()[1], qpos[1])
            edited[1] = qpos[1, 0]
            state.joint_q.assign(edited)
            velocity = state.joint_qd.numpy()
            velocity[1] = 0.2
            state.joint_qd.assign(velocity)
            solver.step(state, state, control, contacts, 0.002)
            np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [1, 1])

    def test_reset_rebuilds_discrete_factors_before_restoring_sleep(self):
        from mujoco_warp._src import sparse_newton_cusolver

        # The row-space path needs at least 256 DOFs. Two trees share a tendon;
        # the others make the model large without increasing articulation depth.
        bodies = []
        for i in range(256):
            policy = ' sleep="never"' if i == 0 else ' sleep="allowed"'
            bodies.append(
                f'<body name="b{i}" pos="{i * 0.1} 0 0"{policy}>'
                f'<joint name="j{i}" type="hinge" axis="0 0 1"/>'
                '<geom type="sphere" size=".01" mass="1"/></body>'
            )
        xml = (
            '<mujoco><option gravity="0 0 0" integrator="discrete" cone="elliptic" jacobian="sparse"/>'
            f"<worldbody>{''.join(bodies)}</worldbody>"
            '<tendon><fixed name="coupled" stiffness="1" damping=".1" armature=".01">'
            '<joint joint="j1" coef="1"/><joint joint="j2" coef="-1"/>'
            "</fixed></tendon></mujoco>"
        )

        with wp.ScopedDevice("cuda:0"):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            builder.add_mjcf(xml)
            model = builder.finalize()
            options = dict(
                enable_sleeping=True,
                integrator="discrete",
                cone="elliptic",
                jacobian="sparse",
                newton_row_capacity=64,
                iterations=2,
                disable_contacts=True,
            )
            original = SolverMuJoCo(model, **options)
            state = model.state()
            velocity = state.joint_qd.numpy()
            velocity[0] = 0.1
            state.joint_qd.assign(velocity)
            control = model.control()
            contacts = newton.CollisionPipeline(model).contacts()
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            assert sparse_newton_cusolver.use_row_newton(original.mjw_model, original.mjw_data)
            for _ in range(20):
                original.step(state, state, control, contacts, 0.002)
            assert int(original.mjw_data.ntree_awake.numpy()[0]) == 1

            fields = (
                "time",
                "qpos",
                "qvel",
                "qacc_warmstart",
                "qacc_constraint",
                "solver_niter",
                "tree_asleep",
                "tree_awake",
                "ntree_awake",
                "body_awake",
                "body_awake_ind",
                "nbody_awake",
                "dof_awake_ind",
                "nv_awake",
            )
            snapshot = {name: wp.clone(getattr(original.mjw_data, name)) for name in fields}
            restored_state = model.state()
            wp.copy(restored_state.joint_q, state.joint_q)
            wp.copy(restored_state.joint_qd, state.joint_qd)
            restored = SolverMuJoCo(model, **options)
            restored.reset(restored_state, flags=0, preserve_sleep=True)
            for name, saved in snapshot.items():
                wp.copy(getattr(restored.mjw_data, name), saved)

            original.step(state, state, control, contacts, 0.002)
            restored.step(restored_state, restored_state, control, contacts, 0.002)
            np.testing.assert_array_equal(restored.mjw_data.overflow.numpy(), [0])
            for name in ("qpos", "qvel", "tree_asleep"):
                expected = getattr(original.mjw_data, name).numpy()
                actual = getattr(restored.mjw_data, name).numpy()
                np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))

    def test_reset_rebuilds_initially_sleeping_tree_state(self):
        model = _build_imported_sleep_policy_model()
        solver = SolverMuJoCo(model, nvmax=3, iterations=2, disable_contacts=True)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        state_0, state_1 = self._sleep_all(solver, state_0, state_1, control, contacts)
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 1)

        joint_q = state_0.joint_q.numpy()
        joint_q[3] = 0.5
        state_0.joint_q.assign(joint_q)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 2)

        solver.reset(state_0, flags=newton.StateFlags.JOINT_Q)

        np.testing.assert_allclose(state_0.joint_q.numpy(), model.joint_q.numpy())
        np.testing.assert_allclose(solver.mjw_data.qpos.numpy()[0], model.joint_q.numpy())
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 3)

        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)

        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 3)
        np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [0])

    def test_resting_tree_sleeps_and_force_wakes_it(self):
        _, solver, state_0, state_1, control, contacts = self._make_sim(enable_sleeping=True, nvmax=1)
        state_0, state_1 = self._sleep_all(solver, state_0, state_1, control, contacts)

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 0)

        control.joint_f.fill_(1.0)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 1)
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 1)

    def test_contact_with_awake_tree_wakes_sleeping_tree(self):
        model = _build_contact_wake_model()
        solver = SolverMuJoCo(model, enable_sleeping=True, nvmax=12, iterations=2, ls_iterations=2)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        state_0, state_1 = self._sleep_all(solver, state_0, state_1, control, contacts)
        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)

        qd = state_0.joint_qd.numpy()
        second_joint_dof = int(model.joint_qd_start.numpy()[1])
        qd[second_joint_dof] = 1.0
        state_0.joint_qd.assign(qd)
        for _ in range(20):
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
            if int(solver.mjw_data.ntree_awake.numpy()[0]) == 2:
                break

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 2)

    def test_reset_wakes_only_selected_worlds(self):
        model, solver, state_0, state_1, control, contacts = self._make_sim(
            world_count=2, enable_sleeping=True, nvmax=1
        )
        state_0, _ = self._sleep_all(solver, state_0, state_1, control, contacts)
        np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])

        # Make the parent state disagree with MuJoCo so an unmasked sync would
        # visibly overwrite the unselected world's native state.
        joint_q = state_0.joint_q.numpy()
        joint_qd = state_0.joint_qd.numpy()
        joint_q[1] += 0.25
        joint_qd[1] += 0.5
        state_0.joint_q.assign(joint_q)
        state_0.joint_qd.assign(joint_qd)
        preserved_names = (
            "qpos",
            "qvel",
            "tree_asleep",
            "tree_awake",
            "body_awake",
            "ntree_awake",
            "nbody_awake",
            "nv_awake",
        )
        before = {name: getattr(solver.mjw_data, name).numpy().copy() for name in preserved_names}

        mask = wp.array([True, False, False], dtype=wp.bool, device=model.device)
        solver.reset(state_0, world_mask=mask, flags=0)

        np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [1, 0])
        np.testing.assert_array_equal(solver.mjw_data.nv_awake.numpy(), [1, 0])
        self.assertLess(int(solver.mjw_data.tree_asleep.numpy()[0, 0]), 0)
        self.assertGreaterEqual(int(solver.mjw_data.tree_asleep.numpy()[1, 0]), 0)
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(solver.mjw_data, name).numpy()[1], values[1], err_msg=name)

        before = {name: getattr(solver.mjw_data, name).numpy().copy() for name in preserved_names}
        all_false = wp.zeros(model.world_count + 1, dtype=wp.bool, device=model.device)
        solver.reset(state_0, world_mask=all_false, flags=0)
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(solver.mjw_data, name).numpy(), values, err_msg=name)

    def test_model_update_wakes_sleeping_trees(self):
        _, solver, state_0, state_1, control, contacts = self._make_sim(enable_sleeping=True, nvmax=1)
        self._sleep_all(solver, state_0, state_1, control, contacts)
        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)

        solver.notify_model_changed(ModelFlags.MODEL_PROPERTIES)

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 1)
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 1)

    def test_captured_model_update_wakes_sleeping_trees(self):
        """Wake every sleeping world when replaying a captured model notification."""
        if wp.get_cuda_device_count() == 0:
            self.skipTest("CUDA graph capture requires a CUDA device")
        device = wp.get_cuda_device(0)
        if not wp.is_mempool_enabled(device):
            self.skipTest("CUDA graph capture requires the CUDA mempool allocator")

        with wp.ScopedDevice(device):
            _, solver, state_0, state_1, control, contacts = self._make_sim(
                world_count=2, enable_sleeping=True, nvmax=1
            )
            solver.notify_model_changed(ModelFlags.ALL)
            with wp.ScopedCapture(device=device) as capture:
                solver.notify_model_changed(ModelFlags.ALL)

            for _ in range(2):
                state_0, state_1 = self._sleep_all(solver, state_0, state_1, control, contacts)
                np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])
                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [1, 1])
                np.testing.assert_array_equal(solver.mjw_data.nv_awake.numpy(), [1, 1])
                self.assertTrue(np.all(solver.mjw_data.tree_asleep.numpy() < 0))

    def test_wake_preserves_overflow_until_reset(self):
        _, solver, state_0, *_ = self._make_sim(enable_sleeping=True, nvmax=1)
        solver.mjw_data.overflow.fill_(64)

        solver.notify_model_changed(ModelFlags.MODEL_PROPERTIES)

        np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [64])
        solver.reset(state_0, flags=0)
        np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [0])

    def test_wake_keeps_fixed_mocap_descendants_awake(self):
        model = _build_mocap_descendant_model()
        solver = SolverMuJoCo(model, enable_sleeping=True, nvmax=0, disable_contacts=True)

        solver.notify_model_changed(ModelFlags.MODEL_PROPERTIES)

        sleep_state = solver._mujoco.mjtSleepState
        np.testing.assert_array_equal(
            solver.mjw_data.body_awake.numpy()[0],
            [
                int(sleep_state.mjS_STATIC),
                int(sleep_state.mjS_AWAKE),
                int(sleep_state.mjS_AWAKE),
            ],
        )

    def test_joint_position_update_wakes_sleeping_tree(self):
        _, solver, state_0, state_1, control, contacts = self._make_sim(enable_sleeping=True, nvmax=1)
        state_0, state_1 = self._sleep_all(solver, state_0, state_1, control, contacts)
        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)

        state_0.joint_q.fill_(0.5)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 1)
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 1)

    def test_joint_position_update_wakes_only_affected_tree(self):
        model = _build_selective_wake_model()
        solver = SolverMuJoCo(model, enable_sleeping=True, nvmax=2, iterations=2, disable_contacts=True)
        state_0 = model.state()
        state_1 = model.state()
        joint_q = state_0.joint_q.numpy()
        joint_q[1] = 0.5
        state_0.joint_q.assign(joint_q)

        collision_pipeline = newton.CollisionPipeline(model)
        solver.step(state_0, state_1, model.control(), collision_pipeline.contacts(), 1.0 / 60.0)

        np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy()[0] < 0, [True, True, False])
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 2)
        np.testing.assert_array_equal(solver.mjw_data.overflow.numpy(), [0])

    def test_sleeping_step_and_reset_support_cuda_graph_capture(self):
        model, solver, state_0, state_1, control, contacts = self._make_sim(enable_sleeping=True, nvmax=1)
        if not model.device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")

        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)

        wp.capture_launch(capture.graph)
        self.assertTrue(np.all(np.isfinite(state_1.joint_q.numpy())))

        all_false = wp.zeros(model.world_count + 1, dtype=wp.bool, device=model.device)
        solver.reset(state_0, world_mask=all_false, flags=0)
        qpos_before = solver.mjw_data.qpos.numpy().copy()
        qvel_before = solver.mjw_data.qvel.numpy().copy()
        tree_asleep_before = solver.mjw_data.tree_asleep.numpy().copy()
        with wp.ScopedCapture(device=model.device) as capture:
            solver.reset(state_0, world_mask=all_false, flags=0)

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver.mjw_data.qpos.numpy(), qpos_before)
        np.testing.assert_array_equal(solver.mjw_data.qvel.numpy(), qvel_before)
        np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy(), tree_asleep_before)

    def test_inplace_step_syncs_zero_velocity_on_sleep_and_stays_asleep(self):
        model = _build_sleep_model()
        solver = SolverMuJoCo(
            model, enable_sleeping=True, nvmax=1, sleep_tolerance=1.0e-3, iterations=2, disable_contacts=True
        )
        state = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        qd = state.joint_qd.numpy()
        qd[0] = 5.0e-4
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        for _ in range(20):
            solver.step(state, state, control, contacts, 0.002)
            if int(solver.mjw_data.ntree_awake.numpy()[0]) == 0:
                break

        self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)
        np.testing.assert_array_equal(state.joint_qd.numpy(), 0.0)
        np.testing.assert_array_equal(state.body_qd.numpy(), 0.0)

        for _ in range(25):
            solver.step(state, state, control, contacts, 0.002)
            self.assertEqual(int(solver.mjw_data.ntree_awake.numpy()[0]), 0)

    def test_joint_velocity_update_wakes_only_affected_tree(self):
        model = _build_selective_wake_model()
        solver = SolverMuJoCo(model, enable_sleeping=True, nvmax=3, iterations=2, disable_contacts=True)
        state = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        qd = state.joint_qd.numpy()
        qd[1] = 0.25
        state.joint_qd.assign(qd)
        solver.step(state, state, control, contacts, 0.002)

        np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy()[0] < 0, [True, True, False])
        self.assertEqual(int(solver.mjw_data.nv_awake.numpy()[0]), 2)

    def test_distant_asleep_free_body_stays_asleep_across_sync(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverMuJoCo.register_custom_attributes(builder)
        awake_body = builder.add_link(
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:sleep_policy": SolverMuJoCo.SleepPolicy.NEVER},
        )
        builder.add_articulation([builder.add_joint_revolute(parent=-1, child=awake_body, axis=(0.0, 0.0, 1.0))])
        distant_body = builder.add_link(
            xform=wp.transform((200.0, -40.0, -5.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            custom_attributes={"mujoco:sleep_policy": SolverMuJoCo.SleepPolicy.INIT},
        )
        builder.add_articulation([builder.add_joint_free(child=distant_body)])
        model = builder.finalize()
        solver = SolverMuJoCo(model, enable_sleeping=True, iterations=2, disable_contacts=True)
        state = model.state()
        control = model.control()
        contacts = newton.CollisionPipeline(model).contacts()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        for _ in range(15):
            solver.step(state, state, control, contacts, 0.002)
            np.testing.assert_array_equal(solver.mjw_data.tree_asleep.numpy()[0] < 0, [True, False])

    def _check_partial_sleep_fk(self, with_mocap: bool, extra_joints: int = 0):
        """Captured in-place steps preserve full FK through sleep, edits, wake, and reset."""
        if wp.get_cuda_device_count() == 0:
            self.skipTest("CUDA graph capture requires a CUDA device")
        device = wp.get_cuda_device(0)
        with wp.ScopedDevice(device):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverMuJoCo.register_custom_attributes(builder)
            awake = builder.add_link(
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
                custom_attributes={"mujoco:sleep_policy": SolverMuJoCo.SleepPolicy.NEVER},
            )
            awake_joint = builder.add_joint_revolute(parent=-1, child=awake, axis=(0.0, 0.0, 1.0))
            builder.add_articulation([awake_joint])
            sleeper = builder.add_link(
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
                custom_attributes={"mujoco:sleep_policy": SolverMuJoCo.SleepPolicy.INIT},
            )
            child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joint = builder.add_joint_revolute(parent=-1, child=sleeper, axis=(0.0, 0.0, 1.0))
            fixed = builder.add_joint_fixed(
                parent=sleeper, child=child, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())
            )
            joints = [joint, fixed]
            for i in range(extra_joints):
                leaf = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                joints.append(
                    builder.add_joint_revolute(
                        parent=sleeper,
                        child=leaf,
                        axis=(0.0, 0.0, 1.0),
                        parent_xform=wp.transform((1.0 + i, 0.0, 0.0), wp.quat_identity()),
                    )
                )
            builder.add_articulation(joints)
            mocap_body = None
            mocap_joint = None
            if with_mocap:
                mocap_body = builder.add_link(is_kinematic=True)
                mocap_joint = builder.add_joint_free(child=mocap_body)
                builder.add_articulation([mocap_joint])
            model = builder.finalize()

            def make_solver():
                # The paired trajectories must be bitwise comparable before FK runs.
                # Unordered native LDL reductions can differ on the wake step.
                return SolverMuJoCo(
                    model,
                    enable_sleeping=True,
                    sleep_tolerance=1.0e-3,
                    iterations=2,
                    disable_contacts=True,
                    deterministic=wp.DeterministicMode.RUN_TO_RUN,
                )

            solver = make_solver()
            full_solver = make_solver()
            full_solver._sleep_fk_joint_treeid = None
            state = model.state()
            full_state = model.state()
            reference = model.state()
            control = model.control()
            contacts = newton.CollisionPipeline(model).contacts()
            kinds = {solver.ObservableKind.BODY_QDD, solver.ObservableKind.BODY_PARENT_F}
            observables = solver.observables(kinds=kinds)
            full_observables = full_solver.observables(kinds=kinds)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            newton.eval_fk(model, full_state.joint_q, full_state.joint_qd, full_state)

            def compare_full_fk():
                wp.copy(reference.body_q, state.body_q)
                wp.copy(reference.body_qd, state.body_qd)
                newton.eval_fk(model, state.joint_q, state.joint_qd, reference)
                for name in ("body_q", "body_qd"):
                    actual = getattr(state, name).numpy()
                    expected = getattr(reference, name).numpy()
                    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)
                for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                    actual = getattr(state, name).numpy()
                    expected = getattr(full_state, name).numpy()
                    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)
                for name in ("qpos", "qvel"):
                    actual = getattr(solver.mjw_data, name).numpy()
                    expected = getattr(full_solver.mjw_data, name).numpy()
                    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)
                for name in ("body_qdd", "body_parent_f"):
                    actual = getattr(observables, name).numpy()
                    expected = getattr(full_observables, name).numpy()
                    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=name)

            solver.step(state, state, control, contacts, 0.002, observables=observables)
            full_solver.step(full_state, full_state, control, contacts, 0.002, observables=full_observables)
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state, state, control, contacts, 0.002, observables=observables)
            with wp.ScopedCapture(device=device) as full_capture:
                full_solver.step(full_state, full_state, control, contacts, 0.002, observables=full_observables)

            def step_and_compare():
                wp.capture_launch(capture.graph)
                wp.capture_launch(full_capture.graph)
                compare_full_fk()

            for _ in range(3):
                step_and_compare()
            np.testing.assert_array_equal(solver.mjw_data.tree_awake.numpy()[0], [1, 0])

            # A sub-threshold pose edit need not wake the tree, but its descendant
            # still has to receive the changed FK output.
            q = state.joint_q.numpy()
            q[1] += 2.0e-7
            state.joint_q.assign(q)
            full_state.joint_q.assign(q)
            step_and_compare()
            self.assertEqual(int(solver.mjw_data.tree_awake.numpy()[0, 1]), 0)

            if extra_joints:
                # An edit in the last joint must participate in the block vote, even
                # when that joint is processed in a subsequent round by its lane.
                q = state.joint_q.numpy()
                last = int(model.joint_q_start.numpy()[joints[-1]])
                q[last] += 2.0e-7
                state.joint_q.assign(q)
                full_state.joint_q.assign(q)
                before = state.body_q.numpy()[leaf].copy()
                step_and_compare()
                self.assertFalse(np.array_equal(state.body_q.numpy()[leaf], before))

            # Body outputs are writable too; restore them just as a full FK does.
            body_q = state.body_q.numpy()
            body_q[child, 0] += 0.25
            state.body_q.assign(body_q)
            full_state.body_q.assign(body_q)
            step_and_compare()

            if with_mocap:
                self.assertGreater(solver.mjw_model.nmocap, 0)
                q = state.joint_q.numpy()
                q[int(model.joint_q_start.numpy()[mocap_joint])] += 0.3
                state.joint_q.assign(q)
                full_state.joint_q.assign(q)
                before = float(state.body_q.numpy()[mocap_body, 0])
                step_and_compare()
                self.assertNotEqual(float(state.body_q.numpy()[mocap_body, 0]), before)

            qd = state.joint_qd.numpy()
            qd[1] = 0.25
            state.joint_qd.assign(qd)
            full_state.joint_qd.assign(qd)
            step_and_compare()
            self.assertEqual(int(solver.mjw_data.tree_awake.numpy()[0, 1]), 1)

            qd = state.joint_qd.numpy()
            qd[1] = 0.0
            state.joint_qd.assign(qd)
            full_state.joint_qd.assign(qd)
            for _ in range(30):
                step_and_compare()
                if int(solver.mjw_data.tree_awake.numpy()[0, 1]) == 0:
                    break
            self.assertEqual(int(solver.mjw_data.tree_awake.numpy()[0, 1]), 0)
            solver.reset(state)
            full_solver.reset(full_state)
            step_and_compare()

    def test_partial_sleep_fk_matches_full_fk_through_edits_and_wake(self):
        self._check_partial_sleep_fk(with_mocap=False)

    def test_partial_sleep_fk_matches_full_fk_with_mocap(self):
        self._check_partial_sleep_fk(with_mocap=True)

    def test_partial_sleep_fk_tracks_edits_in_wide_articulation(self):
        self._check_partial_sleep_fk(with_mocap=False, extra_joints=129)

    def test_multiworld_inplace_step_syncs_zero_velocity_and_selective_world_wake(self):
        model = _build_sleep_model(world_count=2)
        solver = SolverMuJoCo(
            model, enable_sleeping=True, nvmax=1, sleep_tolerance=1.0e-3, iterations=2, disable_contacts=True
        )
        state = model.state()
        control = model.control()
        contacts = newton.CollisionPipeline(model).contacts()
        qd = state.joint_qd.numpy()
        qd[:] = 5.0e-4
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        for _ in range(20):
            solver.step(state, state, control, contacts, 0.002)
            if np.all(solver.mjw_data.ntree_awake.numpy() == 0):
                break

        np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])
        np.testing.assert_array_equal(state.joint_qd.numpy(), 0.0)
        np.testing.assert_array_equal(state.body_qd.numpy(), 0.0)

        # While all worlds stay asleep, inplace steps keep sleeping and skip sync cleanly.
        for _ in range(10):
            solver.step(state, state, control, contacts, 0.002)
            np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 0])

        # Resetting only world 1 clears the single-world sync skip flag and resets world 1's state.
        mask = wp.array([False, True, False], dtype=wp.bool, device=model.device)
        qpos = solver.mjw_data.qpos.numpy()
        qpos[1, 0] = 0.4
        solver.mjw_data.qpos.assign(qpos)
        solver.reset(state, world_mask=mask, flags=ModelFlags.NONE)
        self.assertEqual(int(solver._sleep_already_synced_asleep.numpy()[0]), 0)

        # Waking only world 1 via joint_qd wakes world 1 while world 0 stays asleep and syncs body state.
        qd = state.joint_qd.numpy()
        qd[1] = 0.25
        state.joint_qd.assign(qd)
        solver.step(state, state, control, contacts, 0.002)
        np.testing.assert_array_equal(solver.mjw_data.ntree_awake.numpy(), [0, 1])
        self.assertGreater(abs(float(state.joint_q.numpy()[1])), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
