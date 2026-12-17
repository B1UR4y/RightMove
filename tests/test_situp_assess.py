import math
import unittest

import numpy as np

from situp_assess import ORIGINAL_THRESHOLDS, SitupAssessor
from squat_assess import ERR, NORM, WARN


def pose(height=0, angle=0, foot=0, pelvis=0):
    points = np.zeros((26, 3))
    hip_y = 250 - 200 * pelvis
    shoulder_y = 250 - 200 * height
    shoulder_x = 470 if not angle else 270 + (hip_y - shoulder_y) / math.tan(math.radians(angle))
    coordinates = {
        5: (shoulder_x, shoulder_y), 6: (shoulder_x - 8, shoulder_y),
        11: (270, hip_y), 12: (270, hip_y), 19: (270, hip_y),
        13: (185, 140), 14: (185, 140),
        15: (125, 245 - 200 * foot), 16: (125, 245 - 200 * foot),
        20: (90, 250 - 200 * foot), 21: (90, 250 - 200 * foot),
        24: (125, 250 - 200 * foot), 25: (125, 250 - 200 * foot),
    }
    for index, (x, y) in coordinates.items():
        points[index] = (x, y, .9)
    return points


class SitupTests(unittest.TestCase):
    def setUp(self):
        self.assessor = SitupAssessor()
        self.frame = 0
        self.hold(pose(), 24)
        self.assertIsNotNone(self.assessor.calibration)

    def hold(self, points, frames=12):
        for _ in range(frames):
            self.assessor.update(points, self.frame / 30)
            self.frame += 1

    def test_isolated_movements_are_not_repetitions(self):
        self.hold(pose(foot=.25))
        self.hold(pose(pelvis=.15))
        self.hold(pose(.30, 32))
        self.hold(pose(), 16)
        self.assertEqual(self.assessor.results, [])

    def test_count_requires_return_and_assesses_foot_and_pelvis(self):
        self.hold(pose(.61, 90, foot=.18))
        self.assertEqual(self.assessor.results, [])
        self.hold(pose(pelvis=.14), 20)
        self.assertEqual(len(self.assessor.results), 1)
        self.assertEqual(self.assessor.results[0].rules,
                         {"S1": NORM, "S2": NORM, "S3": ERR, "S4": ERR})

    def test_incomplete_rise_and_descent_on_next_ascent(self):
        self.hold(pose(.51, 68))
        self.hold(pose(.17, 15), 6)
        self.hold(pose(.60, 90))
        self.assertEqual(len(self.assessor.results), 1)
        self.assertEqual(self.assessor.results[0].rules["S1"], ERR)
        self.assertEqual(self.assessor.results[0].rules["S2"], ERR)
        self.hold(pose(), 20)
        self.assertEqual(len(self.assessor.results), 2)

    def test_original_thresholds_remain_available(self):
        for expected, assessor in ((NORM, SitupAssessor()), (WARN, SitupAssessor(ORIGINAL_THRESHOLDS))):
            with self.subTest(expected=expected):
                self.assessor = assessor
                self.frame = 0
                self.hold(pose(), 24)
                self.hold(pose(.61, 90, foot=.08))
                self.hold(pose(), 20)
                self.assertEqual(self.assessor.results[0].rules["S3"], expected)
