"""The map context and route mask both closed-loop plugins draw.

The AlpaSim driver builds them from a trajdata vector map out of a scene's USDZ and
the CARLA driver from the scenario's Lanelet2 map, but a route becomes a corridor and
both become the model's rasters in one place, :mod:`sim_observation.navigation`. This
is what that place promises them; the plugins' own tests need their simulator SDKs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
from navigation.geometry import AUTOE2E_NAVIGATION_GEOMETRY, MAP_CHANNEL_COUNT, MapChannel
from sim_observation.navigation import (
    ROUTE_AHEAD_M,
    STOP_LINE_HALF_WIDTH_M,
    TRAVELLED_PATH_M,
    NavigationMapLayers,
    lane_direction,
    lane_polygon,
    map_context,
    roadblock_lanes,
    route_headings,
    route_mask,
    segment_quads,
    travelled_path,
)

GEOMETRY = AUTOE2E_NAVIGATION_GEOMETRY


def _line(y: float, x0: float, x1: float, points: int | None = None) -> np.ndarray:
    """A straight polyline at ``y``, sampled every metre.

    Closer than the 4 m a lane lookup searches: both plugins' maps are sampled
    finer than that, and a lookup walking vertices would miss a lane that is not.
    """
    x = np.linspace(x0, x1, points if points is not None else int(abs(x1 - x0)) + 1)
    return np.stack([x, np.full_like(x, y)], axis=1)


@dataclass
class Lane:
    centerline: np.ndarray
    polygon: np.ndarray
    successors: tuple[str, ...] = ()
    neighbours: tuple[str, ...] = ()


@dataclass
class FakeNetwork:
    """A :class:`~sim_observation.navigation.LaneNetwork` written out by hand."""

    lanes: dict[str, Lane] = field(default_factory=dict)
    search_radius_m: float = 4.0

    def add(self, lane_id: str, y: float, x0: float, x1: float, **kwargs) -> None:
        centre = _line(y, x0, x1)
        self.lanes[lane_id] = Lane(
            centerline=centre,
            polygon=np.concatenate([_line(y + 1.75, x0, x1), _line(y - 1.75, x0, x1)[::-1]]),
            **kwargs,
        )

    def __contains__(self, lane_id: str) -> bool:
        return lane_id in self.lanes

    def centerline(self, lane_id: str) -> np.ndarray:
        return self.lanes[lane_id].centerline

    def polygon(self, lane_id: str) -> np.ndarray:
        return self.lanes[lane_id].polygon

    def successors(self, lane_id: str):
        return self.lanes[lane_id].successors

    def neighbours(self, lane_id: str):
        return self.lanes[lane_id].neighbours

    def lanes_at(self, point_xyz, heading):
        point = np.asarray(point_xyz, dtype=np.float64)[:2]
        found = []
        for lane_id, lane in self.lanes.items():
            distance = float(np.min(np.linalg.norm(lane.centerline - point, axis=1)))
            if distance > self.search_radius_m:
                continue
            direction = lane_direction(lane.centerline)
            lane_heading = float(np.arctan2(direction[1], direction[0]))
            error = abs(np.arctan2(np.sin(lane_heading - heading), np.cos(lane_heading - heading)))
            if error <= np.pi / 4:
                found.append((distance, lane_id))
        return [lane_id for _, lane_id in sorted(found)]


def _carriageway() -> FakeNetwork:
    """Two same-direction lanes, split at x = 100 m, beside an oncoming one.

    The neighbour lane sits beyond the 4 m lane search, so it can only join the
    corridor through the neighbour expansion.
    """
    network = FakeNetwork()
    network.add("right_a", 0.0, -200.0, 100.0, successors=("right_b",), neighbours=("left_a",))
    network.add("left_a", 4.5, -200.0, 100.0, successors=("left_b",), neighbours=("right_a", "oncoming"))
    network.add("right_b", 0.0, 100.0, 300.0, neighbours=("left_b",))
    network.add("left_b", 4.5, 100.0, 300.0, neighbours=("right_b",))
    network.lanes["oncoming"] = Lane(
        centerline=_line(9.0, 300.0, -200.0),
        polygon=np.concatenate([_line(10.75, -200.0, 300.0), _line(7.25, -200.0, 300.0)[::-1]]),
        neighbours=("left_a",),
    )
    return network


def _route(x0: float, x1: float, points: int = 40) -> np.ndarray:
    x = np.linspace(x0, x1, points)
    return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)


# -- primitives -------------------------------------------------------------


def test_lane_polygon_from_both_edges_runs_up_one_side_and_back() -> None:
    centre, left, right = _line(0.0, 0.0, 10.0, 3), _line(1.75, 0.0, 10.0, 3), _line(-1.75, 0.0, 10.0, 3)
    polygon = lane_polygon(centre, left, right)
    assert polygon.shape == (6, 2)
    np.testing.assert_array_equal(polygon[:3], left)
    np.testing.assert_array_equal(polygon[3:], right[::-1])


def test_segment_quads_widen_a_polyline_to_each_side() -> None:
    quads = segment_quads(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0]]), 0.25)
    assert len(quads) == 2
    assert all(quad.shape == (4, 2) for quad in quads)
    # The first segment runs along +x, so its quad spans y = -0.25 .. 0.25.
    assert quads[0][:, 1].min() == pytest.approx(-0.25)
    assert quads[0][:, 1].max() == pytest.approx(0.25)


def test_segment_quads_skip_a_repeated_point() -> None:
    assert segment_quads(np.array([[0.0, 0.0], [0.0, 0.0]]), 0.25) == []


def test_lane_direction_is_first_to_last() -> None:
    np.testing.assert_allclose(lane_direction(_line(0.0, 0.0, 10.0)), [1.0, 0.0])
    np.testing.assert_allclose(lane_direction(_line(0.0, 10.0, 0.0)), [-1.0, 0.0])


def test_route_headings_carry_the_last_step_to_the_end() -> None:
    headings = route_headings(_route(0.0, 10.0, 5))
    assert len(headings) == 5
    np.testing.assert_allclose(headings, 0.0, atol=1e-12)


# -- the ego's own past -----------------------------------------------------


def test_travelled_path_reaches_back_to_the_rasters_rear_extent() -> None:
    speed = 10.0

    def position_at(time_us: int) -> np.ndarray:
        return np.array([speed * (time_us - 10_000_000) / 1e6, 0.0, 0.0])

    path = travelled_path(position_at, 10_000_000, 0)
    assert path.shape[1] == 3
    assert path[0, 0] < path[-1, 0], "oldest first"
    assert path[-1, 0] <= 0.0, "every point is behind t0"
    travelled = float(np.linalg.norm(path[-1, :2] - path[0, :2]))
    assert TRAVELLED_PATH_M - 10.0 <= travelled <= TRAVELLED_PATH_M


def test_travelled_path_stops_at_the_oldest_pose() -> None:
    def position_at(time_us: int) -> np.ndarray:
        return np.array([10.0 * (time_us - 10_000_000) / 1e6, 0.0, 0.0])

    short = travelled_path(position_at, 10_000_000, 9_000_000)
    assert float(np.linalg.norm(short[-1, :2] - short[0, :2])) <= 10.0


# -- the corridor -----------------------------------------------------------


def test_corridor_takes_the_lane_under_the_route_and_its_neighbour() -> None:
    network = _carriageway()
    lanes = roadblock_lanes(network, _route(-40.0, 60.0), np.array([12.0, 0.0]))
    assert "right_a" in lanes, "the lane the route runs through"
    assert "left_a" in lanes, "its same-carriageway neighbour"


def test_corridor_leaves_out_an_oncoming_neighbour() -> None:
    network = _carriageway()
    lanes = roadblock_lanes(network, _route(-40.0, 60.0), np.array([12.0, 0.0]))
    assert "oncoming" not in lanes


def test_corridor_follows_a_unique_successor_to_the_rasters_reach() -> None:
    network = _carriageway()
    lanes = roadblock_lanes(network, _route(-40.0, 60.0), np.array([12.0, 0.0]))
    assert "right_b" in lanes, "the route stops short; its one successor extends it"
    assert "left_b" in lanes, "which brings that lane's neighbour too"


def test_corridor_stops_at_a_fork() -> None:
    network = _carriageway()
    network.lanes["right_a"].successors = ("right_b", "ramp")
    network.add("ramp", -4.0, 100.0, 300.0)
    lanes = roadblock_lanes(network, _route(-40.0, 60.0), np.array([12.0, 0.0]))
    assert "right_b" not in lanes and "ramp" not in lanes


def test_corridor_stops_beyond_the_rasters_reach() -> None:
    network = _carriageway()
    network.lanes["right_b"] = Lane(
        centerline=_line(0.0, 12.0 + ROUTE_AHEAD_M + 10.0, 400.0),
        polygon=network.lanes["right_b"].polygon,
    )
    lanes = roadblock_lanes(network, _route(-40.0, 60.0), np.array([12.0, 0.0]))
    assert "right_b" not in lanes


def test_a_route_with_no_lane_under_it_adds_nothing() -> None:
    network = _carriageway()
    far = _route(-40.0, 60.0) + np.array([0.0, 60.0, 0.0])
    assert roadblock_lanes(network, far, np.array([12.0, 60.0])) == set()


def test_an_empty_route_has_no_corridor() -> None:
    assert roadblock_lanes(_carriageway(), np.empty((0, 3)), np.zeros(2)) == set()


# -- the rasters ------------------------------------------------------------


def test_map_context_draws_the_training_channels() -> None:
    network = _carriageway()
    layers = NavigationMapLayers(
        drivable_area=[lane.polygon for lane in network.lanes.values()],
        crosswalk=[np.array([[40.0, -2.0], [44.0, -2.0], [44.0, 8.0], [40.0, 8.0]])],
        stop_line=segment_quads(
            np.array([[38.0, -1.75], [38.0, 6.25]]), STOP_LINE_HALF_WIDTH_M
        ),
        lane_centerlines=[lane.centerline for lane in network.lanes.values()],
        lane_boundaries=[lane.polygon for lane in network.lanes.values()],
    )
    context, valid = map_context(layers, (12.0, 0.0, 0.0))
    assert context.shape == (MAP_CHANNEL_COUNT, GEOMETRY.height_px, GEOMETRY.width_px)
    assert context.dtype == np.float32
    assert valid
    assert context[MapChannel.DRIVABLE_AREA].any()
    assert context[MapChannel.CROSSWALK].any()
    assert context[MapChannel.STOP_LINE].any()
    assert context[MapChannel.LANE_CENTERLINE].any()


def test_an_empty_map_is_not_valid() -> None:
    context, valid = map_context(NavigationMapLayers(), (0.0, 0.0, 0.0))
    assert not valid
    assert not context.any()


def test_route_mask_draws_the_corridor_and_the_goal() -> None:
    network = _carriageway()
    mask, valid = route_mask(
        network, _route(-40.0, 60.0), np.array([100.0, 0.0]), (12.0, 0.0, 0.0)
    )
    assert mask.shape == (2, GEOMETRY.height_px, GEOMETRY.width_px)
    assert mask.dtype == np.float32
    assert valid
    assert mask[0].any(), "the corridor"
    assert mask[1].any(), "the goal"


def test_a_route_off_the_map_leaves_the_corridor_empty() -> None:
    network = _carriageway()
    far = _route(-40.0, 60.0) + np.array([0.0, 60.0, 0.0])
    mask, _ = route_mask(network, far, np.array([100.0, 60.0]), (12.0, 60.0, 0.0))
    assert not mask[0].any()


def test_a_goal_beyond_the_raster_closes_the_gate_when_there_is_no_corridor() -> None:
    network = _carriageway()
    far = _route(-40.0, 60.0) + np.array([0.0, 60.0, 0.0])
    mask, valid = route_mask(network, far, np.array([5000.0, 5000.0]), (12.0, 60.0, 0.0))
    assert not valid
    assert not mask.any()
