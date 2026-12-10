"""F-theta frames resampled into the dataset's pinhole views.

The Cosmos3 world model generates NVIDIA's Hyperion cameras through F-theta lenses,
and the checkpoint was trained on a dataset's rectified pinholes. So a dataset camera
is drawn as a *virtual* pinhole at its own mount, from the fisheye cameras that see
it, and the projections the model is given are the virtual camera's — which is only
true if the resampling puts each tile pixel where the lens says it is.

Nothing here needs a simulator: the lens and the view are numpy and torch.
"""

from __future__ import annotations

from types import SimpleNamespace

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "carla_driver"
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

from acs_autoe2e.lens import FthetaLens, SourceCamera, VirtualView  # noqa: E402

LENS_SIZE = (128, 128)
LENS_PRINCIPAL = (63.5, 63.5)
LENS_FOCAL = 60.0
"""An equidistant lens: a ray at ``theta`` lands ``60 * theta`` px from the centre."""

TILE = (100, 100)
VIRTUAL_SIZE = (100, 100)
VIRTUAL_FOCAL = 50.0
VIRTUAL_PRINCIPAL = 49.5
CENTRE_PIXEL = 49
"""The tile pixel whose ray is the virtual camera's optical axis."""


def _lens(max_angle: float = np.pi / 2, cde=(1.0, 0.0, 0.0)) -> FthetaLens:
    return FthetaLens(
        principal_point=LENS_PRINCIPAL,
        angle_to_pixeldist=(0.0, LENS_FOCAL),
        max_angle=max_angle,
        linear_cde=cde,
        image_size_wh=LENS_SIZE,
    )


def _intrinsic() -> np.ndarray:
    return np.array(
        [[VIRTUAL_FOCAL, 0.0, VIRTUAL_PRINCIPAL],
         [0.0, VIRTUAL_FOCAL, VIRTUAL_PRINCIPAL],
         [0.0, 0.0, 1.0]]
    )


def _ry(angle: float) -> np.ndarray:
    """A 4x4 turn about the optical frame's y (down) axis: the camera looks aside."""
    pose = np.eye(4)
    pose[:3, :3] = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)],
         [0.0, 1.0, 0.0],
         [-np.sin(angle), 0.0, np.cos(angle)]]
    )
    return pose


def _view(*sources: SourceCamera) -> VirtualView:
    return VirtualView(_intrinsic(), VIRTUAL_SIZE, np.eye(4), sources)


def _source(name: str = "front", pose: np.ndarray | None = None, **kwargs) -> SourceCamera:
    return SourceCamera(name, _lens(**kwargs), np.eye(4) if pose is None else pose)


# -- the lens ---------------------------------------------------------------


def _param(poly=(0.0, LENS_FOCAL), max_angle=1.2, cde=(1.0, 0.0, 0.0)):
    return SimpleNamespace(
        principal_point_x=LENS_PRINCIPAL[0],
        principal_point_y=LENS_PRINCIPAL[1],
        angle_to_pixeldist_poly=list(poly),
        max_angle=max_angle,
        linear_cde=SimpleNamespace(linear_c=cde[0], linear_d=cde[1], linear_e=cde[2]),
    )


def test_a_declared_lens_is_read_as_declared() -> None:
    lens = FthetaLens.from_proto(_param(), LENS_SIZE)
    assert lens.principal_point == LENS_PRINCIPAL
    assert lens.angle_to_pixeldist == (0.0, LENS_FOCAL)
    assert lens.max_angle == pytest.approx(1.2)
    assert lens.image_size_wh == LENS_SIZE


def test_an_unstated_max_angle_is_half_a_turn_of_the_axis() -> None:
    """alpasim leaves it 0 where the lens does not state one."""
    assert FthetaLens.from_proto(_param(max_angle=0.0), LENS_SIZE).max_angle == pytest.approx(
        np.pi / 2
    )


def test_an_unstated_linear_c_is_one() -> None:
    """c scales the offset; 0 would collapse every ray onto one column."""
    assert FthetaLens.from_proto(_param(cde=(0.0, 0.0, 0.0)), LENS_SIZE).linear_cde[0] == 1.0


def test_a_lens_without_a_polynomial_is_refused() -> None:
    with pytest.raises(ValueError, match="angle_to_pixeldist_poly"):
        FthetaLens.from_proto(_param(poly=()), LENS_SIZE)


def test_the_optical_axis_lands_on_the_principal_point() -> None:
    pixels, seen = _lens().pixels(np.array([0.0, 0.0, 1.0]))
    assert pixels == pytest.approx(LENS_PRINCIPAL)
    assert bool(seen)


@pytest.mark.parametrize("angle", [0.1, 0.4, 0.9])
def test_a_ray_lands_at_the_radius_its_angle_asks_for(angle: float) -> None:
    ray = np.array([np.sin(angle), 0.0, np.cos(angle)])
    pixels, seen = _lens().pixels(ray)
    assert pixels[0] == pytest.approx(LENS_PRINCIPAL[0] + LENS_FOCAL * angle)
    assert pixels[1] == pytest.approx(LENS_PRINCIPAL[1])
    assert bool(seen)


def test_a_ray_past_the_lens_angle_is_not_seen() -> None:
    angle = 0.5
    ray = np.array([np.sin(angle), 0.0, np.cos(angle)])
    assert not bool(_lens(max_angle=angle - 0.01).pixels(ray)[1])
    assert bool(_lens(max_angle=angle + 0.01).pixels(ray)[1])


def test_a_ray_that_lands_off_the_image_is_not_seen() -> None:
    """Within the lens's angle, but past the sensor: 60 * 1.2 rad is 72 px of 64."""
    angle = 1.2
    ray = np.array([np.sin(angle), 0.0, np.cos(angle)])
    assert not bool(_lens(max_angle=np.pi / 2).pixels(ray)[1])


def test_the_linear_terms_shear_the_offset() -> None:
    angle = 0.4
    ray = np.array([np.sin(angle), 0.0, np.cos(angle)])
    offset = LENS_FOCAL * angle
    sheared, _ = _lens(cde=(2.0, 0.0, 0.5)).pixels(ray)
    assert sheared[0] == pytest.approx(LENS_PRINCIPAL[0] + 2.0 * offset)
    assert sheared[1] == pytest.approx(LENS_PRINCIPAL[1] + 0.5 * offset)


def test_a_whole_array_of_rays_is_mapped_at_once() -> None:
    rays = np.zeros((4, 5, 3))
    rays[..., 2] = 1.0
    pixels, seen = _lens().pixels(rays)
    assert pixels.shape == (4, 5, 2) and seen.shape == (4, 5)
    assert seen.all()


# -- the virtual view -------------------------------------------------------


def test_the_tiles_centre_samples_the_lenss_centre() -> None:
    """The whole chain: tile pixel -> virtual ray -> source frame -> lens -> grid."""
    grids, _ = _view(_source()).grids(TILE)
    grid, = grids
    assert grid.shape == (1, TILE[0], TILE[1], 2)
    # grid_sample's coordinates: the source's principal point is its centre.
    assert grid[0, CENTRE_PIXEL, CENTRE_PIXEL].numpy() == pytest.approx([0.0, 0.0], abs=1e-6)


def test_an_off_centre_tile_pixel_samples_where_the_lens_puts_it() -> None:
    column = CENTRE_PIXEL + 20
    grids, _ = _view(_source()).grids(TILE)
    sampled_u = float(grids[0][0, CENTRE_PIXEL, column, 0])

    # The ray of that pixel, and where an equidistant lens lands it.
    lateral = (column + 0.5 - VIRTUAL_PRINCIPAL) / VIRTUAL_FOCAL
    expected_pixel = LENS_PRINCIPAL[0] + LENS_FOCAL * np.arctan2(lateral, 1.0)
    expected_grid = (expected_pixel + 0.5) / LENS_SIZE[0] * 2 - 1
    assert sampled_u == pytest.approx(expected_grid, abs=1e-6)


def test_a_source_that_looks_aside_sees_the_axis_off_its_centre() -> None:
    angle = 0.3
    grids, _ = _view(_source(pose=_ry(angle))).grids(TILE)
    sampled_u = float(grids[0][0, CENTRE_PIXEL, CENTRE_PIXEL, 0])
    expected_pixel = LENS_PRINCIPAL[0] - LENS_FOCAL * angle
    assert sampled_u == pytest.approx((expected_pixel + 0.5) / LENS_SIZE[0] * 2 - 1, abs=1e-6)


def test_a_wide_lens_covers_the_whole_tile_and_a_narrow_one_does_not() -> None:
    assert _view(_source()).coverage_by_source(TILE) == [pytest.approx(1.0)]
    narrow, = _view(_source(max_angle=0.2)).coverage_by_source(TILE)
    assert 0.0 < narrow < 0.2


def test_coverage_is_reported_per_source_in_order() -> None:
    view = _view(_source("wide"), _source("narrow", max_angle=0.2))
    wide, narrow = view.coverage_by_source(TILE)
    assert wide == pytest.approx(1.0)
    assert narrow < wide


def test_drawing_keeps_the_sources_that_draw_and_their_order() -> None:
    view = _view(_source("first"), _source("second"), _source("blind", max_angle=1e-6))
    drawn = view.drawing(TILE)
    # The first source takes every pixel, so the second draws nothing either.
    assert drawn.source_ids == ["first"]


def test_drawing_keeps_a_source_that_fills_what_the_first_leaves() -> None:
    view = _view(_source("centre", max_angle=0.2), _source("rest"))
    assert view.drawing(TILE).source_ids == ["centre", "rest"]


def test_a_pixel_no_source_sees_is_pointed_out_of_the_frame() -> None:
    grids, covered = _view(_source(max_angle=0.2)).grids(TILE)
    grid = grids[0][0]
    assert covered == pytest.approx(0.2, abs=0.2)
    assert float(grid[CENTRE_PIXEL, CENTRE_PIXEL].abs().max()) < 1.0, "the centre is drawn"
    assert float(grid[0, 0].min()) == pytest.approx(2.0), "a corner is not"


def test_two_sources_never_draw_one_pixel_twice() -> None:
    view = _view(_source("centre", max_angle=0.2), _source("rest"))
    (first, second), covered = view.grids(TILE)
    drawn_first = first[0].abs().max(dim=-1).values <= 1.0
    drawn_second = second[0].abs().max(dim=-1).values <= 1.0
    assert not bool((drawn_first & drawn_second).any())
    assert covered == pytest.approx(float((drawn_first | drawn_second).float().mean()), abs=1e-6)


def test_the_grids_of_a_tile_size_are_built_once() -> None:
    """A view draws the same tile on every prediction of a session."""
    view = _view(_source())
    assert view.grids(TILE)[0][0] is view.grids(TILE)[0][0]


# -- rendering --------------------------------------------------------------


def _image(value: float) -> torch.Tensor:
    return torch.full((3, LENS_SIZE[1], LENS_SIZE[0]), value)


def test_a_covered_tile_takes_its_sources_colour() -> None:
    tile = _view(_source()).render([_image(0.25)], TILE)
    assert tile.shape == (3, TILE[0], TILE[1])
    assert tile == pytest.approx(torch.full_like(tile, 0.25), abs=1e-6)


def test_what_no_source_draws_stays_black() -> None:
    tile = _view(_source(max_angle=0.2)).render([_image(1.0)], TILE)
    assert float(tile[:, CENTRE_PIXEL, CENTRE_PIXEL].min()) == pytest.approx(1.0)
    assert float(tile[:, 0, 0].max()) == pytest.approx(0.0)


def test_two_sources_fill_one_tile_between_them() -> None:
    view = _view(_source("centre", max_angle=0.2), _source("rest"))
    tile = view.render([_image(1.0), _image(0.5)], TILE)
    assert float(tile[:, CENTRE_PIXEL, CENTRE_PIXEL].min()) == pytest.approx(1.0)
    assert float(tile[:, 0, 0].max()) == pytest.approx(0.5)
    # Neither source adds to the other's pixels.
    assert float(tile.max()) == pytest.approx(1.0)


def test_a_view_without_a_frame_cannot_be_drawn() -> None:
    with pytest.raises(ValueError, match="at least one source frame"):
        _view(_source()).render([], TILE)


def test_the_tile_is_drawn_at_the_size_asked_for() -> None:
    """The tile size is the model's, and is not the virtual camera's own."""
    half = (TILE[0] // 2, TILE[1] // 2)
    tile = _view(_source()).render([_image(0.25)], half)
    assert tile.shape == (3, half[0], half[1])
    assert tile == pytest.approx(torch.full_like(tile, 0.25), abs=1e-6)
