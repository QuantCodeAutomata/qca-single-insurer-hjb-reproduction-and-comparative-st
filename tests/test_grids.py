"""Tests for src/grids.py — state, control, and time grid construction."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from grids import build_state_grid, make_grid
from params import BenchmarkParams, GridParams


@pytest.fixture
def p():
    return BenchmarkParams()


@pytest.fixture
def gp():
    return GridParams.fast()


@pytest.fixture
def grids(p, gp):
    return build_state_grid(p, gp)


# ---------------------------------------------------------------------------
# build_state_grid
# ---------------------------------------------------------------------------

class TestBuildStateGrid:
    def test_keys_present(self, grids):
        for key in ('x', 'y', 't', 'u', 'dx', 'dy', 'dt', 'du'):
            assert key in grids, f"Missing key: {key}"

    def test_x_array_length(self, gp, grids):
        assert len(grids['x']) == gp.Nx

    def test_y_array_length(self, gp, grids):
        assert len(grids['y']) == gp.Ny

    def test_t_array_length(self, p, gp, grids):
        # t array should have Nt+1 entries: t_0, t_1, ..., t_Nt
        assert len(grids['t']) == gp.Nt + 1

    def test_x_range(self, grids):
        assert grids['x'][0] == pytest.approx(-1.0, abs=1e-10)
        assert grids['x'][-1] == pytest.approx(3.0, abs=1e-10)

    def test_y_range(self, grids):
        assert grids['y'][0] == pytest.approx(-0.75, abs=1e-10)
        assert grids['y'][-1] == pytest.approx(0.75, abs=1e-10)

    def test_t_range(self, p, grids):
        assert grids['t'][0] == pytest.approx(0.0, abs=1e-10)
        assert grids['t'][-1] == pytest.approx(p.T, abs=1e-10)

    def test_monotone_grids(self, grids):
        assert np.all(np.diff(grids['x']) > 0), "x grid must be strictly increasing"
        assert np.all(np.diff(grids['y']) > 0), "y grid must be strictly increasing"
        assert np.all(np.diff(grids['t']) > 0), "t grid must be strictly increasing"

    def test_uniform_spacing(self, grids):
        dx = np.diff(grids['x'])
        np.testing.assert_allclose(dx, dx[0], rtol=1e-10)
        dy = np.diff(grids['y'])
        np.testing.assert_allclose(dy, dy[0], rtol=1e-10)

    def test_dx_positive(self, grids):
        assert grids['dx'] > 0
        assert grids['dy'] > 0
        assert grids['dt'] > 0

    def test_u_range(self, grids):
        assert grids['u'][0] == pytest.approx(0.0, abs=1e-10)
        assert grids['u'][-1] == pytest.approx(2.0, abs=1e-10)

    def test_u_length(self, gp, grids):
        # u grid has Nu+1 nodes (0 inclusive through 2 inclusive)
        assert len(grids['u']) == gp.Nu + 1


# ---------------------------------------------------------------------------
# make_grid
# ---------------------------------------------------------------------------

class TestMakeGrid:
    def test_returns_four_elements(self, p):
        result = make_grid(p, mode='FAST')
        assert len(result) == 4

    def test_gp_has_spacings(self, p):
        x, y, t, gp_out = make_grid(p, mode='FAST')
        assert gp_out.dx > 0
        assert gp_out.dy > 0
        assert gp_out.dt > 0

    def test_mode_coarse_alias(self, p):
        """COARSE and FAST should produce identical grids."""
        x1, y1, t1, gp1 = make_grid(p, mode='FAST')
        x2, y2, t2, gp2 = make_grid(p, mode='COARSE')
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)

    def test_medium_finer_than_fast(self, p):
        _, _, _, gp_fast = make_grid(p, mode='FAST')
        _, _, _, gp_med = make_grid(p, mode='MEDIUM')
        assert gp_med.dx < gp_fast.dx
        assert gp_med.dy < gp_fast.dy

    def test_gp_instance_passthrough(self, p):
        gp_custom = GridParams(Nt=30, Nx=30, Ny=15, Nu=10, Nz=30, z_max=20.0)
        x, y, t, gp_out = make_grid(p, mode=gp_custom)
        assert len(x) == 30
        assert len(y) == 15
