"""Focus stability checks on small numeric test patterns. No portraits or video export."""

import unittest

import cv2
import numpy as np

from sketch import lip_detail


class LipDetailTests(unittest.TestCase):
    def setUp(self):
        self.centers = [(48, 66)] * 24
        pattern = np.full((96, 96, 3), 117, np.float32)
        pattern[62:71, 32:65] = 48
        pattern[63:66, 36:61] = 208
        pattern[63:66, 40:61:6] = 161
        self.frames = [cv2.GaussianBlur(pattern, (0, 0), s) for s in (0.85, 1.23, 1.03, 1.08) * 6]

    def test_less_flicker_without_lowering_average_focus(self):
        delta = lip_detail.corrections(self.frames, self.centers)
        base = np.stack([f + 0.52 * (f - cv2.GaussianBlur(f, (0, 0), 0.92)) for f in self.frames])

        def focus(images):
            region = images[:, 56:78, 29:67, 0]
            return np.array([cv2.Laplacian(x, cv2.CV_32F).std() for x in region])

        before, after = focus(base), focus(base + delta[..., None])
        self.assertLess(np.abs(np.diff(after)).mean(), np.abs(np.diff(before)).mean())
        self.assertGreater(after.mean(), 0.95 * before.mean())
        self.assertLessEqual(np.abs(delta).max(), 9)
        self.assertFalse(delta[:, :48].any())
        self.assertFalse(delta[:, :, :16].any())

    def test_no_other_frame_is_copied_into_a_flat_patch(self):
        self.frames[10].fill(100)
        original = np.stack(self.frames)
        change = lip_detail.corrections(self.frames, self.centers)
        np.testing.assert_array_equal(self.frames, original)
        np.testing.assert_allclose(change[10], 0, atol=1e-4)

    def test_stationary_and_short_sequences(self):
        for n in (1, 2, 24):
            delta = lip_detail.corrections([self.frames[0]] * n, [(24, 68)] * n)
            np.testing.assert_allclose(delta, 0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
