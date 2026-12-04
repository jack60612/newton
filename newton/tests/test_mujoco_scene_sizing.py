# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import warp as wp

import newton
from newton._src.solvers.mujoco.sizing import _contact_points, _scene_constraint_capacity, _structural_constraint_rows
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


@requires(*MUJOCO_MODULES)
class TestMuJoCoSceneSizing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global mujoco, mujoco_warp  # noqa: PLW0603 -- optional test dependencies
        import mujoco
        import mujoco_warp

    def capacity(self, model):
        with wp.ScopedDevice("cpu"):
            return _scene_constraint_capacity(model, mujoco_warp.put_model(model))

    def test_no_dispatch_pairs_reserve_broadphase_capacity(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><asset>
            <hfield name="terrain" nrow="2" ncol="2" size="1 1 1 .1"/>
            </asset><worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="hfield" hfield="terrain"/></body>
            <body mocap="true"><geom type="hfield" hfield="terrain"/></body>
            </worldbody></mujoco>
        """)
        self.assertEqual(_contact_points(model, 0, 1), 0)
        self.assertEqual(_contact_points(model, 1, 2), 0)
        with wp.ScopedDevice("cpu"):
            device_model = mujoco_warp.put_model(model)
            candidates = len(device_model.nxn_filtered_index.numpy())
            self.assertGreater(candidates, 0)
            rows, contacts = _scene_constraint_capacity(model, device_model)
            self.assertEqual(rows, 1)
            self.assertEqual(contacts, candidates)
            data = mujoco_warp.put_data(model, mujoco.MjData(model), njmax=rows, nconmax=contacts)
            self.assertEqual(data.naconmax, candidates)

    def test_native_inactive_equality_is_not_a_capacity_bound(self):
        # Independent C MuJoCo model: no Newton conversion or farm-sim code.
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="b"><freejoint/>
            <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
            </body></worldbody><equality>
            <connect body1="b" anchor="0 0 0" active="false"/>
            </equality></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(data.nefc, 0)
        self.assertEqual(self.capacity(model), (4, 0))
        data.eq_active[0] = True
        mujoco.mj_forward(model, data)
        self.assertEqual(data.nefc, 3)

    def test_future_contact_and_explicit_pair_dimension(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
            <geom name="floor" type="plane" size="1 1 .1"/>
            <body pos="0 0 2"><freejoint/>
            <geom name="box" type="box" size=".1 .1 .1"/>
            </body></worldbody><contact>
            <pair geom1="floor" geom2="box" condim="6"/>
            </contact></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        self.assertEqual(self.capacity(model), (80, 8))
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        self.assertEqual(self.capacity(model), (48, 8))
        data.qpos[2] = 0.05
        mujoco.mj_forward(model, data)
        self.assertGreater(data.ncon, 0)
        self.assertLessEqual(data.ncon, 8)
        self.assertLessEqual(data.nefc, 48)

    def test_inactive_limits_and_friction(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><compiler angle="radian"/><worldbody>
            <body><joint name="j" range="-1 1" frictionloss=".1"/>
            <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
            </body></worldbody><tendon>
            <fixed name="t" limited="true" range="-2 2" frictionloss=".1">
            <joint joint="j" coef="1"/></fixed></tendon></mujoco>
        """)
        self.assertEqual(_structural_constraint_rows(model), 4)
        self.assertEqual(self.capacity(model), (4, 0))

    def test_native_solver_allocates_future_contacts_per_world(self):
        template = newton.ModelBuilder()
        body = template.add_link(xform=wp.transform(wp.vec3(0, 0, 2), wp.quat_identity()))
        joint = template.add_joint_free(body)
        template.add_articulation([joint])
        template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        template.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        with wp.ScopedDevice("cpu"):
            solver = SolverMuJoCo(builder.finalize(device="cpu"), separate_worlds=True)
        expected_rows, expected_contacts = _scene_constraint_capacity(solver.mj_model, solver.mjw_model)
        self.assertEqual(solver.mjw_data.njmax, expected_rows)
        self.assertEqual(solver.mjw_data.naconmax, 2 * expected_contacts)
        self.assertGreater(expected_contacts, solver.mj_data.ncon)

    def test_explicit_capacities_are_preserved(self):
        builder = newton.ModelBuilder()
        body = builder.add_link()
        joint = builder.add_joint_free(body)
        builder.add_articulation([joint])
        builder.add_shape_sphere(body, radius=0.1)
        with wp.ScopedDevice("cpu"):
            model = builder.finalize(device="cpu")
            solver = SolverMuJoCo(model, njmax=17, nconmax=19)
        self.assertEqual(solver.mjw_data.njmax, 17)
        self.assertEqual(solver.mjw_data.naconmax, 19)

    def test_newton_workspace_cannot_exceed_constraint_capacity(self):
        """Invalid row workspace requests fail instead of silently changing capacity."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(ValueError, "newton_row_capacity"):
            SolverMuJoCo(model, njmax=4, newton_row_capacity=5)

    def test_newton_workspace_overflow_is_reported_and_cleared_after_reset(self):
        """A refused row solve is visible, and a selected-world reset permits a clean step."""
        from mujoco_warp._src.sparse_newton_cusolver import use_row_newton

        bodies = []
        for i in range(1024):
            geom = '<geom type="sphere" size=".05" pos=".15 0 0" condim="3"/>' if i < 2 else ""
            bodies.append(
                f'<body pos="{0.4 * i} 0 .045">'
                '<inertial pos=".15 0 0" mass="1" diaginertia=".02 .02 .02"/>'
                f'<joint name="j{i}" type="hinge" axis="0 1 0" damping=".1" armature=".01"/>'
                f"{geom}</body>"
            )
        xml = (
            '<mujoco><worldbody><geom type="plane" size="1000 1000 .1"/>'
            + "".join(bodies)
            + '</worldbody><tendon><fixed damping=".4"><joint joint="j0" coef="1"/>'
            '<joint joint="j1" coef="-.7"/></fixed></tendon></mujoco>'
        )
        template = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(template)
        template.add_mjcf(xml)
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_world(template)
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(
            model,
            solver="newton",
            integrator="discrete",
            cone="elliptic",
            jacobian="sparse",
            tolerance=1e-8,
            iterations=500,
            njmax=16,
            njmax_nnz=128,
            nconmax=4,
            newton_row_capacity=5,
        )
        self.assertTrue(use_row_newton(solver.mjw_model, solver.mjw_data))
        state, output = model.state(), model.state()
        observables = solver.observables({solver.ObservableKind.OVERFLOW})
        solver.step(state, output, model.control(), None, 0.002, observables=observables)
        flag = int(mujoco_warp.OverflowType.NEWTON_ROWS)
        self.assertEqual(int(solver.mjw_data.nefc.numpy()[0]), 6)
        self.assertTrue(int(observables.overflow.numpy()[0]) & flag)
        self.assertTrue(int(solver.mjw_data.overflow.numpy()[0]) & flag)
        self.assertEqual(int(solver.mjw_data.solver_niter.numpy()[0]), 0)

        solver.reset(state, world_mask=wp.array([True, False], dtype=wp.bool, device="cpu"))
        q = state.joint_q.numpy()
        starts = model.joint_q_start.numpy()
        for name in ("j0", "j1"):
            joint = next(i for i, label in enumerate(model.joint_label) if label.rsplit("/", 1)[-1] == name)
            q[starts[joint]] = -0.2
        state.joint_q.assign(q)
        solver.step(state, output, model.control(), None, 0.002, observables=observables)
        self.assertEqual(int(solver.mjw_data.nefc.numpy()[0]), 0)
        self.assertEqual(int(solver.mjw_data.overflow.numpy()[0]), 0)
        self.assertEqual(int(observables.overflow.numpy()[0]), 0)

    def test_zero_constraint_scene_keeps_pinned_integrator_path(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body><freejoint/>
            <geom size=".1" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>
        """)
        self.assertEqual(self.capacity(model), (1, 0))


if __name__ == "__main__":
    unittest.main()
