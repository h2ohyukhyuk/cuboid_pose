from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch

import numpy as np


PROJECT = Path(__file__).resolve().parent
projection = run_path(str(PROJECT / "ex-cuboid-projection.py"))


class CuboidProjectionTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics, _ = projection["camera_matrices"]()
        self.sides = projection["CORNER_SIDES"]
        self.model = (self.sides - 0.5) * [0.6, 0.4, 0.3]
        self.model /= np.linalg.norm(self.model, axis=1).max()

    def test_front_side_and_corner_views(self):
        for translation, count in (
            ([0, 0, 4], 4), ([1.4, 0, 4], 6), ([1.4, 1.4, 4], 7),
        ):
            with self.subTest(translation=translation):
                visible, _ = projection["visible_cuboid_features"](self.model + translation)
                self.assertEqual(visible.sum(), count)

    def test_fewer_than_four_detections_are_rejected(self):
        pixels = np.array([[300, 200], [320, 240], [360, 280], [260, 280]], dtype=float)
        for count in range(4):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "At least 4"):
                    projection["estimate_unmatched_translation"](
                        self.model, pixels[:count], self.intrinsics,
                    )
                sample = projection["make_detected_points"](
                    pixels, np.arange(4) < count,
                )
                self.assertIn("최소 4개", sample.error)
                self.assertEqual(len(sample.picked), 0)

    def test_detection_keeps_all_in_frame_visible_points(self):
        pixels = np.array([[10, 20], [60, 50], [90, 210], [200, 220], [310, 300], [400, 300], [800, 300]])
        visible = np.array([True, True, True, True, True, False, True])
        sample = projection["make_detected_points"](pixels, visible)
        self.assertIsNone(sample.error)
        np.testing.assert_array_equal(sample.picked, pixels[:5])

    def test_detection_keeps_both_points_in_a_close_pair(self):
        pixels = np.array([[100, 100], [112, 100], [180, 100], [100, 180], [180, 180]])
        sample = projection["make_detected_points"](pixels, np.ones(len(pixels), dtype=bool))
        self.assertIsNone(sample.error)
        np.testing.assert_array_equal(sample.picked, pixels)

    def test_reconstruction_status_detects_position_error_at_unchanged_size(self):
        check = projection["max_corner_error"]
        status = projection["reconstruction_status"]
        self.assertIn("여부: 일치", status(check(self.model, self.model[::-1]))[0])
        shifted = self.model + [0.001, 0, 0]
        self.assertAlmostEqual(check(self.model, shifted), 0.001)
        self.assertIn("여부: 불일치", status(check(self.model, shifted))[0])

    def test_seed_507_uses_four_points_and_recovers_the_correct_face(self):
        rng, phase, camera = projection["initial_simulation"]()
        scene = projection["create_simulation_scene"](0, phase, camera)
        capture = projection["simulate_observations"](scene, rng, use_depth=False)
        self.assertIsNotNone(capture.observations)
        detections = capture.observations.detected_pixels
        self.assertEqual(len(detections), 4)
        distances = np.linalg.norm(detections[:, None] - detections[None, :], axis=2)
        self.assertLess(distances[np.triu_indices(4, 1)].min(), 24)
        result = projection["solve_observations"](capture.observations, rng, fit_threshold=1e-6)
        self.assertEqual(len(result.search.matched_indices), 4)
        self.assertAlmostEqual(np.linalg.norm(result.search.anchors[0] - result.search.anchors[1]), distances.max())
        actual_t = scene.camera_rotation @ (scene.object_center - camera)
        np.testing.assert_allclose(result.scales[1].translation_m, actual_t, atol=1e-8)
        self.assertAlmostEqual(result.scales[1].scale, scene.model_radius, places=8)

    def test_exactly_four_detections_get_distinct_visible_matches(self):
        points = self.model + [1.0, 0.7, 5.0]
        visible, _ = projection["visible_cuboid_features"](points)
        pixels = projection["project_camera_points"](points, self.intrinsics)
        indices = np.flatnonzero(visible & projection["in_image"](pixels))
        detected = pixels[indices[[2, 0, 3, 1]]]

        result = projection["estimate_unmatched_translation"](self.model, detected, self.intrinsics)
        reprojected_points = self.model + result.translation
        visible, _ = projection["visible_cuboid_features"](reprojected_points)
        reprojected = projection["project_camera_points"](reprojected_points, self.intrinsics)
        matched = result.matched_indices
        self.assertEqual(len(np.unique(matched)), 4)
        distances = np.linalg.norm(detected[:, None] - detected[None, :], axis=2)
        self.assertAlmostEqual(np.linalg.norm(result.anchors[0] - result.anchors[1]), distances.max())
        self.assertTrue((visible & projection["in_image"](reprojected))[matched].all())
        np.testing.assert_allclose(reprojected[matched], detected, atol=1e-8)

    def test_hypothesis_with_hidden_anchor_is_discarded_before_scoring(self):
        front = self.sides[:, 2] == 0
        translation = np.array([0.0, 0.0, 4.0])
        detected = projection["project_camera_points"](
            self.model[front] + translation, self.intrinsics,
        )
        hidden_anchor = self.model[~front][0]
        visible_anchor = self.model[front][0]
        chosen_pair = np.stack((hidden_anchor, visible_anchor))

        def translate_only_hidden_pair(points, *_):
            if np.array_equal(points, chosen_pair):
                return translation
            return np.array([0.0, 0.0, -4.0])

        solve = projection["estimate_unmatched_translation"]
        with patch.dict(
            solve.__globals__, estimate_translation=translate_only_hidden_pair,
            assignment_indices=lambda *_: self.fail("hidden anchor reached scoring"),
        ):
            with self.assertRaisesRegex(ValueError, "visible in-frame anchors"):
                solve(self.model, detected, self.intrinsics)

    def test_hidden_rear_face_is_excluded_even_when_pixels_coincide(self):
        front = self.sides[:, 2] == 0
        back = ~front
        translation = np.array([0, 0, 4.0])
        project = projection["project_camera_points"]
        pixels = project(self.model[front] + translation, self.intrinsics)
        rear_translation = translation + self.model[front][0] - self.model[back][0]
        np.testing.assert_allclose(
            project(self.model[back] + rear_translation, self.intrinsics), pixels,
        )
        visible, _ = projection["visible_cuboid_features"](self.model + rear_translation)
        self.assertFalse(visible[back].any())
        result = projection["estimate_unmatched_translation"](
            self.model, pixels[[2, 0, 3, 1]], self.intrinsics,
        )
        np.testing.assert_allclose(result.translation, translation, atol=1e-10)
        self.assertTrue(front[result.matched_indices].all())
        self.assertEqual(len(np.unique(result.matched_indices)), 4)

    def test_coincident_detections_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct pixels"):
            projection["estimate_unmatched_translation"](
                self.model, np.full((4, 2), 240), self.intrinsics,
            )

    def test_coplanar_cloud_cannot_produce_six_faces(self):
        uv = np.array([(x, y) for x in range(6) for y in range(6)], dtype=float)
        cloud = np.column_stack((uv, np.zeros(len(uv))))
        fit = projection["cuboid_fitting_functions"]()["fit_normalized_cuboid"]
        with self.assertRaises(ValueError):
            fit(cloud, np.random.default_rng(17))

    def test_offscreen_bottom_vertices_can_recover_scale(self):
        scene = self.create_scene(0, 35)
        metric = (scene.vertices - scene.camera_position) @ scene.camera_rotation.T
        metric += [4, 0, 0]
        ground = np.r_[scene.camera_rotation[:, 2], scene.camera_position[2]]
        scale, pixels, intersections = projection["estimate_scale_from_ground_plane"](
            metric / scene.model_radius, scene.intrinsics, ground,
        )
        self.assertGreater(len(pixels), 0)
        self.assertFalse(projection["in_image"](pixels).any())
        self.assertAlmostEqual(scale, scene.model_radius, places=10)
        np.testing.assert_allclose(intersections @ ground[:3] + ground[3], 0, atol=1e-10)

    def test_ground_plane_through_camera_cannot_define_scale(self):
        with self.assertRaisesRegex(ValueError, "카메라 중심"):
            projection["estimate_scale_from_ground_plane"](
                self.model + [0, 0, 4], self.intrinsics, np.array([0, 1, 0, 0]),
            )

    def test_moving_scene_recovers_translation_and_all_three_scales(self):
        for elapsed, yaw, camera_shift in (
            (0, 0, [0, 0, 0]),
            (2, 15, [0.2, -0.1, 0.1]),
            (8, 45, [-0.2, 0.2, -0.1]),
            (16, 90, [0.1, 0.1, 0.2]),
            (28, 150, [-0.1, -0.2, 0.2]),
            (40, 225, [0, 0.2, -0.2]),
            (54, 315, [-0.2, -0.1, -0.1]),
        ):
            with self.subTest(elapsed=elapsed, yaw=yaw, camera_shift=camera_shift):
                scene = self.create_scene(elapsed, yaw, camera_shift)
                self.assertAlmostEqual(scene.vertices[:, 2].min(), 0.0)
                observed, rng = self.full_detections(scene)
                result = projection["solve_observations"](observed, rng, fit_threshold=1e-6)
                actual_t = scene.camera_rotation @ (scene.object_center - scene.camera_position)
                self.assertEqual(result.planes.shape, (6, 4))
                self.assertEqual(result.search.model_points.shape, (8, 3))
                self.assertLess(result.search.total_distance, 1e-7)
                self.assertEqual(len(result.search.matched_indices), len(result.used_pixels))
                self.assertLessEqual(len(result.used_pixels), len(observed.detected_pixels))
                self.assertEqual(len(result.scales), 3)
                for method in result.scales:
                    with self.subTest(scale_method=method.label):
                        self.assertIsNotNone(method.scale, method.status)
                        self.assertAlmostEqual(method.scale, scene.model_radius, places=7)
                        np.testing.assert_allclose(method.translation_m, actual_t, atol=1e-7)

    def test_insufficient_detections_still_produce_a_debug_figure(self):
        scene = self.create_scene(0, 0, [9, 0, 0])
        rng = np.random.default_rng(7)
        capture = projection["simulate_observations"](scene, rng, use_depth=False)
        self.assertIsNone(capture.observations)
        self.assertIn("최소 4개", capture.error)
        trial = projection["run_trial"]
        with patch.dict(trial.__globals__, create_simulation_scene=lambda *args: scene):
            fig = trial(rng, elapsed=0, phase=np.zeros(6),
                        camera_position=scene.camera_position, use_depth=False)
        self.assertIn("최소 4개", fig.layout.annotations[-1].text)

    def test_missing_scale_inputs_leave_normalized_pose_available(self):
        observed, rng = self.full_detections(self.create_scene(2, 25))
        observed = observed._replace(ground_plane=None, known_height=None, minimum_z_depth=None)
        result = projection["solve_observations"](observed, rng, fit_threshold=1e-6)
        self.assertLess(result.search.total_distance, 1e-7)
        self.assertTrue(all(method.scale is None for method in result.scales))

    def test_overhead_camera_projects_hidden_bottom_face_for_scale(self):
        scene = projection["create_simulation_scene"](
            0, np.zeros(6), projection["CAMERA_POSITION_CENTER"],
        )
        np.testing.assert_allclose(scene.camera_rotation[2], [0, 0, -1])
        capture = projection["simulate_observations"](scene, np.random.default_rng(7), use_depth=False)
        np.testing.assert_array_equal(capture.reference.visible_vertices, self.sides[:, 2] == 1)
        result = projection["solve_observations"](
            capture.observations, np.random.default_rng(13), fit_threshold=1e-6,
        )
        self.assertEqual(len(capture.observations.detected_pixels), 4)
        self.assertEqual(len(result.search.matched_indices), 4)
        depth, plane, height = result.scales
        self.assertIsNone(depth.scale)
        self.assertAlmostEqual(plane.scale, scene.model_radius, places=7)
        self.assertEqual(len(result.bottom_pixels), 4)
        expected_ground = (scene.vertices[self.sides[:, 2] == 0] - scene.camera_position) @ scene.camera_rotation.T
        distances = np.linalg.norm(result.ground_points[:, None] - expected_ground[None, :], axis=2)
        np.testing.assert_allclose(distances.min(axis=1), 0, atol=1e-7)
        self.assertAlmostEqual(height.scale, scene.model_radius, places=7)
        actual_t = scene.camera_rotation @ (scene.object_center - scene.camera_position)
        np.testing.assert_allclose(height.translation_m, actual_t, atol=1e-7)

    def create_scene(self, elapsed, yaw, camera_shift=(0, 0, 0)):
        phase = np.array([0.15, 0.35, 0.5, 0.2, 0.6, 0.0])
        phase[5] = np.radians(yaw) - 2 * np.pi * elapsed / 80
        camera = np.array([1.3, -1.3, 1.3]) + camera_shift
        return projection["create_simulation_scene"](
            elapsed, phase, camera, camera_direction=np.array([-1.0, 1.0, -1.0]),
        )

    def full_detections(self, scene):
        rng = np.random.default_rng(19)
        capture = projection["simulate_observations"](scene, rng, use_depth=True)
        self.assertIsNotNone(capture.observations, capture.error)
        image = capture.reference
        visible = image.visible_vertices & projection["in_image"](image.pixels, scene.image_size)
        # Use all visible detections for tests that assert the ground-truth metric pose.
        pixels = image.pixels[visible][::-1]
        return capture.observations._replace(detected_pixels=pixels), rng


if __name__ == "__main__":
    unittest.main()
