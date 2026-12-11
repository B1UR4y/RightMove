from dataclasses import replace
import unittest

import numpy as np

from pushup_assess import KeypointFilter, PushupAssessor, measure, raised_head_status
from squat_assess import ERR, NA, NORM, WARN


BOXES = [[100, 50, 520, 250]]


def pose(depth=0, wrist_shift=0):
    points = np.zeros((26, 3))
    for side in range(2):
        for index, (x, y) in {
            3: (176, 97 + depth), 5: (200, 100 + depth),
            7: (200 + .6 * depth, 150 + .30 * depth), 9: (200 + wrist_shift, 200),
            11: (345, 135 + .55 * depth), 13: (415, 160), 15: (490, 190),
        }.items():
            points[index + side] = (x, y, .99 if side == 0 else .7)
    points[0] = (163, 109 + depth, .99)
    return points


class PushupTests(unittest.TestCase):
    def setUp(self):
        self.pushup = PushupAssessor(30)

    def feed(self, depths, wrist_shift=0):
        for depth in depths:
            self.pushup.update(BOXES, [pose(depth, wrist_shift)])

    def test_setup_hint_and_recovery(self):
        for shift, code, hint in (
            (-15, "P7", "Поставьте кисти ниже."),
            (10, "P8", "Поставьте кисти выше."),
            (8, None, "Поставьте кисти под плечи."),
        ):
            with self.subTest(shift=shift):
                self.pushup.recalibrate()
                self.feed([0] * 35, wrist_shift=shift)
                self.assertIsNone(self.pushup.calibration)
                self.assertEqual(self.pushup.setup_issue, code)
                self.assertEqual(self.pushup.hint, hint)
                self.feed([0] * 50)
                self.assertIsNotNone(self.pushup.calibration)
                self.assertIsNone(self.pushup.setup_issue)
                self.assertEqual(self.pushup.results, [])

    def test_setup_requires_full_pushup_stance(self):
        cases = {
            "kneeling": [(13, (360, 198)), (15, (405, 196))],
            "knees_on_floor_with_feet_back": [(13, (410, 198))],
            "hips_too_high": [(11, (345, 12))],
            "raised_support": [(15, (490, 260))],
            "ankles_hidden": [(15, (490, 190, .1))],
        }
        for name, changes in cases.items():
            with self.subTest(pose=name):
                self.pushup.recalibrate()
                self.feed([0] * (self.pushup.setup_frames // 2))
                self.assertGreater(self.pushup.progress, 0)
                points = pose()
                for index, values in changes:
                    points[index:index + 2, :len(values)] = values
                for _ in range(35):
                    self.pushup.update(BOXES, [points])
                self.assertIsNone(self.pushup.calibration)
                self.assertIsNone(self.pushup.setup_issue)
                self.assertEqual(self.pushup.progress, 0)
                self.assertTrue(self.pushup.hint)
                mirrored = pose()
                mirrored[:, 0] = 640 - mirrored[:, 0]
                for _ in range(50):
                    self.pushup.update(BOXES, [mirrored])
                self.assertIsNotNone(self.pushup.calibration)

    def test_setup_waits_when_wrists_cross_correct_range(self):
        self.feed([0] * 35, wrist_shift=-15)
        self.assertEqual(self.pushup.setup_issue, "P7")
        self.feed([0] * 30)
        self.assertIsNone(self.pushup.calibration)
        self.assertGreater(self.pushup.progress, 0)
        self.feed([0] * 35, wrist_shift=15)
        self.assertIsNone(self.pushup.calibration)
        self.assertEqual(self.pushup.setup_issue, "P8")
        self.assertEqual(self.pushup.progress, 0)
        self.feed([0] * 30)
        self.assertIsNone(self.pushup.calibration)
        self.feed([0] * 20)
        self.assertIsNotNone(self.pushup.calibration)

    def test_setup_restarts_hold_after_gap_between_frames(self):
        for i in range(30):
            self.pushup.update(BOXES, [pose()], at=i / 30)
        self.assertGreater(self.pushup.progress, 0)
        self.pushup.update(BOXES, [pose()], at=2)
        self.assertIsNone(self.pushup.calibration)
        self.assertEqual(self.pushup.progress, 0)
        for i in range(1, 41):
            self.pushup.update(BOXES, [pose()], at=2 + i / 30)
        self.assertIsNotNone(self.pushup.calibration)

    def test_setup_recognizes_forward_wrists_with_biased_keypoints(self):
        points = pose(wrist_shift=8)
        points[7, 0] = 224
        for direction in (1, -1):
            with self.subTest(direction=direction):
                self.pushup.recalibrate()
                sample = points.copy()
                sample[:, 0] = 320 + direction * (sample[:, 0] - 320)
                self.assertLess(measure(sample, 0).wrist_offset, 0)
                for _ in range(self.pushup.setup_frames - 1):
                    self.pushup.update(BOXES, [sample])
                self.assertIsNone(self.pushup.setup_issue)
                self.pushup.update(BOXES, [sample])
                self.assertEqual(self.pushup.setup_issue, "P7")
                self.assertIsNone(self.pushup.calibration)

    def test_consecutive_cycles_and_unfinished_descent(self):
        self.feed([0] * 50)
        down = list(np.linspace(0, 60, 16))
        up = down[::-1]
        self.feed(down + up + down + up + down)
        self.assertEqual(self.pushup.flush(), [])
        self.assertEqual(len(self.pushup.results), 2)
        self.assertLess(self.pushup.results[0].end_frame, self.pushup.results[1].bottom_frame)
        self.assertEqual(set(self.pushup.results[1].rules), {"P1", "P2", "P3", "P4", "P5", "P6"})

    def test_tracking_gap_cannot_close_a_cycle(self):
        self.feed([0] * 50 + list(np.linspace(0, 60, 16)))
        calibration = self.pushup.calibration
        track = self.pushup.track_id
        for _ in range(25):
            self.pushup.update([], [])
        self.assertIs(self.pushup.calibration, calibration)
        self.feed([0])
        self.assertNotEqual(self.pushup.track_id, track)
        self.assertIs(self.pushup.calibration, calibration)
        self.assertEqual(self.pushup.results, [])
        down = list(np.linspace(0, 60, 16))
        self.feed(down + down[::-1] + [0] * 15)
        self.assertEqual(len(self.pushup.results), 1)

    def test_explicit_recalibration_still_resets_setup(self):
        self.feed([0] * 50)
        self.assertIsNotNone(self.pushup.calibration)
        self.pushup.recalibrate()
        self.assertIsNone(self.pushup.calibration)
        self.assertEqual(self.pushup.progress, 0)

    def test_assessment_and_overlay_use_same_filtered_points(self):
        self.feed([0] * 50)
        raw = pose()
        raw[5, 1] += 10
        frame, _ = self.pushup.update(BOXES, [raw])
        self.assertEqual(raw[5, 1], 110)
        self.assertLess(frame.kpts[5, 1], raw[5, 1])
        calibration = self.pushup.calibration
        self.assertEqual(self.pushup.buffer[-1][1], measure(frame.kpts, calibration.side, calibration.scale))

    def test_filter_does_not_interpolate_across_missing_points(self):
        keypoints = KeypointFilter()
        raw = pose()
        keypoints.update(raw, 0)
        missing = pose()
        missing[5, 2] = .1
        self.assertEqual(keypoints.update(missing, .03)[5, 2], .1)
        moved = pose(30)
        np.testing.assert_array_equal(keypoints.update(moved, .06)[5], moved[5])
        np.testing.assert_array_equal(keypoints.update(raw, .5)[5], raw[5])

    def test_raised_head_severity_and_position_check(self):
        self.assertEqual(raised_head_status(50, .08), ERR)
        self.assertEqual(raised_head_status(51, .08), WARN)
        self.assertEqual(raised_head_status(53, .08), NORM)
        self.assertEqual(raised_head_status(46, .14), NORM)
        self.assertEqual(raised_head_status(None, .08), NA)
        self.assertEqual(raised_head_status(64, .16, 47, .10, .01), ERR)
        self.assertEqual(raised_head_status(64, .08, 43, -.05, -.09), NORM)

    def test_head_assessment_rejects_misleading_relative_drop(self):
        self.feed([0] * 50)
        self.pushup.start, self.pushup.low, self.pushup.end = 10, 24, 38
        self.pushup.top, self.pushup.bottom = 100, 160
        self.pushup.motion_scale = self.pushup.calibration.scale
        reference = replace(measure(pose(), 0), nose=.17, ear=.05, pitch=65)
        for bottom, top, expected in (
            ((.08, .00, 64), (-.05, -.09, 43), (NORM, NORM)),
            ((.17, .08, 70), (.06, -.01, 45), (NORM, ERR)),
            ((.29, .14, 90), (.17, .05, 65), (ERR, NORM)),
        ):
            with self.subTest(bottom=bottom, top=top):
                self.pushup.buffer.clear()
                for frame, values in ((10, None), (24, bottom), (38, top)):
                    sample = reference if values is None else replace(
                        reference, nose=values[0], ear=values[1], pitch=values[2]
                    )
                    self.pushup.buffer.extend((i, sample) for i in range(frame - 6, frame + 1))
                result = self.pushup.complete("top_confirmed")
                self.assertGreater(result.features["head_drop"], 1.80)
                self.assertEqual((result.rules["P5"], result.rules["P6"]), expected)


if __name__ == "__main__":
    unittest.main()
