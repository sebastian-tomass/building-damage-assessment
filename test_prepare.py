"""Small regression fixtures for the two decisions most sensitive to pixel geometry."""

import unittest

import numpy as np
from shapely.geometry import Polygon, box

from prepare import FEATURES, PER_DATE, check_footprints, extract, footprint_mask, image_channels


class PreparationTests(unittest.TestCase):
    def test_joined_roof_fragments_and_one_date_contact_are_excluded(self):
        # Imagine adjoining chips cut the same rectangular roof into these two pieces.
        right_edge_piece = box(1020, 20, 1024, 30)
        left_edge_piece = box(0, 20, 4, 30)
        reference_geo = {"wkt": box(-79.001, 34.000, -79.000, 34.001).wkt}
        for piece in (right_edge_piece, left_edge_piece):
            mask, reason = check_footprints(
                {"wkt": piece.wkt}, {"wkt": piece.wkt}, reference_geo, reference_geo)
            self.assertIsNone(mask)
            self.assertEqual(reason, "tile_boundary")

        # These outlines match closely. Only one date is within 0.001 px of the edge.
        just_inside = {"wkt": box(0.002, 20, 4, 30).wkt}
        touching = {"wkt": box(0.0005, 20, 4, 30).wkt}
        for pre, post in ((just_inside, touching), (touching, just_inside)):
            _, reason = check_footprints(pre, post, reference_geo, reference_geo)
            self.assertEqual(reason, "tile_boundary")
        _, reason = check_footprints(just_inside, just_inside, reference_geo, reference_geo)
        self.assertEqual(reason, "eligible")

    def test_pixel_centres_holes_and_paired_image_features(self):
        # Twelve centres inside the outer square remain after removing its central hole.
        polygon = Polygon(box(1, 1, 5, 5).exterior.coords,
                          [box(2, 2, 4, 4).exterior.coords])
        rows, cols = footprint_mask(polygon)
        expected_centres = {(y, x) for x in range(1, 5) for y in range(1, 5)
                            if x in (1, 4) or y in (1, 4)}
        self.assertEqual(set(zip(rows, cols)), expected_centres)

        # Planar intensity surfaces have known gradients everywhere in the mask.
        y, x = np.indices((6, 6))
        pre_offsets = np.array([0.03, 0, -0.02])
        post_offsets = np.array([-0.01, 0.02, 0.04])
        pre_rgb = (0.25 + 0.09*x)[:, :, None] + pre_offsets
        post_rgb = (0.48 - 0.07*x + 0.02*y)[:, :, None] + post_offsets
        values = extract(pre_rgb, post_rgb, image_channels(pre_rgb), image_channels(post_rgb),
                         rows, cols)

        weights = np.array([0.2126, 0.7152, 0.0722])
        pre_base = 0.25 + 0.09*cols
        post_base = 0.48 - 0.07*cols + 0.02*rows
        expected_pre = [*(pre_base.mean()+pre_offsets), pre_base.mean()+pre_offsets@weights,
                        pre_base.std(), 0.09, 1.0]
        expected_post = [*(post_base.mean()+post_offsets), post_base.mean()+post_offsets@weights,
                         post_base.std(), np.hypot(0.07, 0.02), 0.0]
        self.assertEqual(list(values), FEATURES)
        for name, before, after in zip(PER_DATE, expected_pre, expected_post, strict=True):
            self.assertAlmostEqual(values[f"pre_{name}"], before, places=6)
            self.assertAlmostEqual(values[f"post_{name}"], after, places=6)
            self.assertAlmostEqual(values[f"delta_{name}"], after-before, places=6)
        change = post_base - pre_base
        offset_change = post_offsets - pre_offsets
        self.assertAlmostEqual(values["mean_absolute_brightness_change"],
                               np.abs(change + offset_change@weights).mean(), places=6)
        self.assertAlmostEqual(values["mean_absolute_rgb_change"],
                               np.abs(change[:, None] + offset_change).mean(), places=6)


if __name__ == "__main__":
    unittest.main()
