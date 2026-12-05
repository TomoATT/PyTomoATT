import unittest
from os.path import join
from tempfile import TemporaryDirectory

import numpy as np

from pytomoatt.io.asciimodel import ASCIIModel
from pytomoatt.utils.common import ignore_nan_3d


def _linear_velocity(dep, lat, lon):
    return 5.0 + 0.02 * dep + 0.1 * lat - 0.05 * lon


class TestASCIIModel(unittest.TestCase):
    min_max_dep = [-10.0, 40.0]
    min_max_lat = [21.0, 29.0]
    min_max_lon = [101.0, 109.0]
    n_rtp = [6, 9, 9]

    def _grid_from_points(self, points):
        with TemporaryDirectory() as tmpdir:
            fname = join(tmpdir, "model.txt")
            np.savetxt(fname, points)
            model = ASCIIModel(fname)
            model.read_ascii()
            vel = model.griddata(
                self.min_max_dep, self.min_max_lat,
                self.min_max_lon, self.n_rtp,
            )
        return model, vel

    def _expected(self, model):
        dep, lat, lon = np.meshgrid(model.dd, model.tt, model.pp, indexing="ij")
        return _linear_velocity(dep, lat, lon)

    def test_regular_grid_in_any_row_order(self):
        lon = np.linspace(100.0, 110.0, 6)
        lat = np.linspace(20.0, 30.0, 5)
        dep = np.linspace(0.0, 50.0, 4)
        dd, la, lo = np.meshgrid(dep, lat, lon, indexing="ij")
        points = np.c_[
            lo.ravel(), la.ravel(), dd.ravel(),
            _linear_velocity(dd, la, lo).ravel(),
        ]
        points = np.random.default_rng(0).permutation(points)

        model, vel = self._grid_from_points(points)

        expected = self._expected(model)
        # depth axis runs from 40 to -10 km; -10 km is above the model top
        # and is filled by the nearest layer
        np.testing.assert_allclose(vel[:-1], expected[:-1], atol=1e-10)
        np.testing.assert_allclose(vel[-1], vel[-2])

    def test_scattered_points_fall_back_to_griddata(self):
        rng = np.random.default_rng(1)
        corners = np.array(
            np.meshgrid([0.0, 50.0], [20.0, 30.0], [100.0, 110.0], indexing="ij")
        ).reshape(3, -1).T
        inner = np.c_[
            rng.uniform(0.0, 50.0, 300),
            rng.uniform(20.0, 30.0, 300),
            rng.uniform(100.0, 110.0, 300),
        ]
        dep, lat, lon = np.vstack([corners, inner]).T
        points = np.c_[lon, lat, dep, _linear_velocity(dep, lat, lon)]
        self.assertIsNone(
            ASCIIModel._to_regular_grid(points[:, [2, 1, 0]], points[:, 3])
        )

        model, vel = self._grid_from_points(points)

        expected = self._expected(model)
        np.testing.assert_allclose(vel[:-1], expected[:-1], atol=1e-8)

    def test_to_regular_grid_rejects_incomplete_or_duplicated_grid(self):
        axis = np.array([0.0, 1.0])
        coords = np.array(np.meshgrid(axis, axis, axis, indexing="ij"))
        coords = coords.reshape(3, -1).T
        values = np.arange(len(coords), dtype=float)

        axes, volume = ASCIIModel._to_regular_grid(coords, values)
        self.assertEqual(volume.shape, (2, 2, 2))
        np.testing.assert_array_equal(volume.ravel(), values)

        self.assertIsNone(
            ASCIIModel._to_regular_grid(coords[:-1], values[:-1])
        )
        duplicated = coords.copy()
        duplicated[-1] = duplicated[0]
        self.assertIsNone(ASCIIModel._to_regular_grid(duplicated, values))


class TestIgnoreNan3D(unittest.TestCase):
    def test_fills_nan_by_nearest_node(self):
        data = np.arange(27, dtype=float).reshape(3, 3, 3)
        data[0] = np.nan
        data[2, 2, 2] = np.nan

        filled = ignore_nan_3d(data)

        np.testing.assert_array_equal(filled[0], data[1])
        self.assertFalse(np.isnan(filled).any())
        self.assertIn(filled[2, 2, 2], {data[1, 2, 2], data[2, 1, 2], data[2, 2, 1]})
        self.assertTrue(np.isnan(data[0]).all())

    def test_without_nan_returns_copy(self):
        data = np.ones((2, 2, 2))
        filled = ignore_nan_3d(data)
        np.testing.assert_array_equal(filled, data)
        self.assertIsNot(filled, data)

    def test_all_nan_raises(self):
        with self.assertRaisesRegex(ValueError, "all values are NaN"):
            ignore_nan_3d(np.full((2, 2, 2), np.nan))


if __name__ == "__main__":
    unittest.main()
