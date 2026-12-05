import numpy as np
from ..utils.common import init_axis, ignore_nan_3d
from ..setuplog import SetupLog
from scipy.interpolate import griddata, RegularGridInterpolator


class ASCIIModel():
    def __init__(self, fname:str) -> None:
        self.fname = fname
        self.log = SetupLog()
    
    def read_ascii(self, usecols=(0, 1, 2, 3), comments='#', sep=None):
        """read ascii file with columns .

        :param usecols: columns order by lon/lat/dep/vel, defaults to (0, 1, 2, 3)
        :type usecols: tuple or list, optional
        :param comments: _description_, defaults to '#'
        :type comments: str, optional
        :param sep: _description_, defaults to None
        :type sep: _type_, optional
        """
        self.points = np.loadtxt(
            self.fname, usecols=usecols,
            comments=comments, 
            delimiter=sep
        )

    @staticmethod
    def _to_regular_grid(coords, values):
        """Reshape points into a 3D volume if they form a complete regular grid.

        :param coords: Point coordinates with shape ``(n, 3)``
        :type coords: numpy.ndarray
        :param values: Point values with shape ``(n,)``
        :type values: numpy.ndarray
        :return: ``(axes, volume)`` with ascending axes, or ``None`` if the
                 points are scattered, incomplete or duplicated
        :rtype: tuple or None
        """
        axes, axis_indices = [], []
        for column in coords.T:
            axis, axis_index = np.unique(column, return_inverse=True)
            if axis.size < 2:
                return None
            axes.append(axis)
            axis_indices.append(axis_index.ravel())
        shape = tuple(axis.size for axis in axes)
        if np.prod(shape) != values.size:
            return None
        flat_index = np.ravel_multi_index(axis_indices, shape)
        if np.unique(flat_index).size != flat_index.size:
            return None
        volume = np.empty(values.size, dtype=float)
        volume[flat_index] = values
        return axes, volume.reshape(shape)

    def griddata(self, min_max_dep, min_max_lat, min_max_lon, n_rtp):
        """Linearly interpolate velocity into regular grids

        If the input points form a complete regular lon/lat/dep grid,
        trilinear interpolation is used, which is much faster than
        Delaunay-based interpolation. Otherwise the points are treated as
        scattered and interpolated by :func:`scipy.interpolate.griddata`.
        Grid nodes outside the input model take the value of the nearest
        interpolated node.

        :param min_max_dep: min and max depth, ``[min_dep, max_dep]``
        :type min_max_dep: list
        :param min_max_lat: Min and max latitude, ``[min_lat, max_lat]``
        :type min_max_lat: list
        :param min_max_lon: Min and max longitude, ``[min_lon, max_lon]``
        :type min_max_lon: list
        :param n_rtp: number of dimensions [ndep, nlat, nlon]
        :type n_rtp: list
        :param type: Type of velocity. Only vp and vs are available 
        :type type: str
        """
        self.dd, self.tt, self.pp, _, _, _, = init_axis(
            min_max_dep, min_max_lat, min_max_lon, n_rtp
        )

        # Grid data 
        new_dep, new_lat, new_lon = np.meshgrid(self.dd, self.tt, self.pp, indexing='ij')
        coords = self.points[:, [2, 1, 0]]
        values = self.points[:, 3]
        regular_grid = self._to_regular_grid(coords, values)
        if regular_grid is not None:
            axes, volume = regular_grid
            self.log.Modellog.info(
                'Input model is on a regular grid, using trilinear interpolation'
            )
            interpolator = RegularGridInterpolator(
                axes, volume, method='linear',
                bounds_error=False, fill_value=np.nan
            )
            grid_vp = interpolator(
                np.stack([new_dep, new_lat, new_lon], axis=-1)
            )
        else:
            self.log.Modellog.info(
                'Input model is scattered, grid data with Delaunay '
                'triangulation, please wait for a few minutes'
            )
            grid_vp = griddata(
                coords,
                values,
                (new_dep, new_lat, new_lon),
                method='linear'
            )

        # Set NaN to nearest value
        vel = ignore_nan_3d(grid_vp)
        self.log.Modellog.info('Done.')

        return vel
        