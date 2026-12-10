import unittest

import numpy as np

from pushup_assess import KeypointFilter, PushupAssessor, measure


BOXES = [[100, 50, 520, 250]]


def pose(depth=0, wrist_shift=0):
    points = np.zeros((26, 3))
    for side in range(2):
        for index, (x, y) in {
            3: (176, 97 + depth), 5: (200, 100 + depth),
            7: (200 + .6 * depth, 150 + .30 * depth), 9: (200 + wrist_shift, 200),
            11: (345, 135 + .55 * depth), 15: (490, 190),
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
        self.feed([0] * 35, wrist_shift=24)
        self.assertIsNone(self.pushup.calibration)
        self.assertEqual(self.pushup.hint, "Поставьте кисти под плечи.")
        self.feed([0] * 35)
        self.assertIsNotNone(self.pushup.calibration)
        self.assertEqual(self.pushup.results, [])

    def test_consecutive_cycles_and_unfinished_descent(self):
        self.feed([0] * 35)
        down = list(np.linspace(0, 60, 16))
        up = down[::-1]
        self.feed(down + up + down + up + down)
        self.assertEqual(self.pushup.flush(), [])
        self.assertEqual(len(self.pushup.results), 2)
        self.assertLess(self.pushup.results[0].end_frame, self.pushup.results[1].bottom_frame)
        self.assertEqual(set(self.pushup.results[1].rules), {"P1", "P2", "P3", "P4", "P5"})

    def test_tracking_gap_cannot_close_a_cycle(self):
        self.feed([0] * 35 + list(np.linspace(0, 60, 16)))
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
        self.feed([0] * 35)
        self.assertIsNotNone(self.pushup.calibration)
        self.pushup.recalibrate()
        self.assertIsNone(self.pushup.calibration)
        self.assertEqual(self.pushup.progress, 0)

    def test_assessment_and_overlay_use_same_filtered_points(self):
        self.feed([0] * 35)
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


if __name__ == "__main__":
    unittest.main()
