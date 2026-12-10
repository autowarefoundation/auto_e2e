"""The CARLA driver's map, read from a scenario's Lanelet2 file.

An ACS map is written in the ``local`` frame of the ego poses: its geometry is in
``local_x`` / ``local_y`` tags, and the WGS84 it also carries is a placeholder
(autoware_carla_scenario#285). Only Autoware's parser reads those tags, so the test
is skipped where the installed Lanelet2 binding cannot name it.

The map below is the shape that exercises the corridor: two same-direction lanes of
one carriageway, split in the middle so the second half follows the first, an
oncoming carriageway beside them, a crosswalk and a stop line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "carla_driver"
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

pytest.importorskip("lanelet2", reason="the CARLA driver needs simple-lanelet2")

from acs_autoe2e.scene_map import (  # noqa: E402
    AUTOWARE_PARSER,
    SceneMap,
    SceneMaps,
    load_lanelet2_map,
)
from navigation.geometry import (  # noqa: E402
    AUTOE2E_NAVIGATION_GEOMETRY,
    MAP_CHANNEL_COUNT,
    MapChannel,
)

GEOMETRY = AUTOE2E_NAVIGATION_GEOMETRY

# Node ids are allocated per (x, y) so that lanelets meeting end to end share their
# points and lanes beside each other share the bound between them -- which is what
# gives Lanelet2 its topology.
_NODES: dict[tuple[float, float], int] = {}
_NEXT = [1]


def _node(x: float, y: float) -> str:
    key = (round(x, 3), round(y, 3))
    if key not in _NODES:
        _NODES[key] = _NEXT[0]
        _NEXT[0] += 1
    return str(_NODES[key])


def _nodes_xml() -> str:
    return "\n".join(
        f'  <node id="{identifier}" lat="0.0" lon="0.0">'
        f'<tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/><tag k="ele" v="0"/></node>'
        for (x, y), identifier in sorted(_NODES.items(), key=lambda item: item[1])
    )


def _way(identifier: int, points: list[tuple[float, float]], **tags: str) -> str:
    refs = "".join(f'<nd ref="{_node(*point)}"/>' for point in points)
    body = "".join(f'<tag k="{key}" v="{value}"/>' for key, value in tags.items())
    return f'  <way id="{identifier}">{refs}{body}</way>'


def _lanelet(identifier: int, left: int, right: int, **tags: str) -> str:
    body = "".join(f'<tag k="{key}" v="{value}"/>' for key, value in tags.items())
    return (
        f'  <relation id="{identifier}">'
        f'<member type="way" role="left" ref="{left}"/>'
        f'<member type="way" role="right" ref="{right}"/>'
        f'<tag k="type" v="lanelet"/><tag k="location" v="urban"/>{body}</relation>'
    )


def _town_osm() -> str:
    _NODES.clear()
    _NEXT[0] = 1
    xs_a = [float(x) for x in range(0, 101, 5)]
    xs_b = [float(x) for x in range(100, 201, 5)]

    def line(identifier: int, y: float, xs: list[float], **tags: str) -> str:
        return _way(identifier, [(x, y) for x in xs], type="line_thin", **tags)

    ways = [
        line(100, -1.75, xs_a, subtype="solid"),
        line(101, 1.75, xs_a, subtype="dashed"),
        line(102, 5.25, xs_a, subtype="solid"),
        line(103, -1.75, xs_b, subtype="solid"),
        line(104, 1.75, xs_b, subtype="dashed"),
        line(105, 5.25, xs_b, subtype="solid"),
        # The oncoming carriageway runs the other way.
        _way(106, [(x, 8.75) for x in reversed(xs_a + xs_b[1:])], type="line_thin", subtype="solid"),
        _way(107, [(x, 12.25) for x in reversed(xs_a + xs_b[1:])], type="line_thin", subtype="solid"),
        _way(108, [(40.0, -1.75), (40.0, 5.25)], type="line_thin", subtype="solid"),
        _way(109, [(44.0, -1.75), (44.0, 5.25)], type="line_thin", subtype="solid"),
        _way(110, [(38.0, -1.75), (38.0, 1.75)], type="stop_line"),
    ]
    lanelets = [
        _lanelet(200, 101, 100, subtype="road", one_way="yes"),
        _lanelet(201, 102, 101, subtype="road", one_way="yes"),
        _lanelet(202, 104, 103, subtype="road", one_way="yes", turn_direction="straight"),
        _lanelet(203, 105, 104, subtype="road", one_way="yes"),
        _lanelet(204, 107, 106, subtype="road", one_way="yes"),
        _lanelet(205, 109, 108, subtype="crosswalk", one_way="no"),
    ]
    body = "\n".join(ways + lanelets)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="autoe2e-test">\n'
        + _nodes_xml()
        + "\n"
        + body
        + "\n</osm>\n"
    )


@pytest.fixture(scope="module")
def town(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("acs_map") / "town.osm"
    path.write_text(_town_osm(), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def scene_map(town: Path) -> SceneMap:
    return SceneMap.from_file(town)


# -- the local frame --------------------------------------------------------


def test_the_map_is_read_in_its_local_frame(town: Path) -> None:
    """The lat/lon in the file is a placeholder; local_x/local_y is the frame."""
    lanelet_map, _ = load_lanelet2_map(town)
    lanelet = lanelet_map.laneletLayer[200]
    left = np.array([[point.x, point.y] for point in lanelet.leftBound])
    assert left[:, 1] == pytest.approx(1.75)
    assert left[:, 0].min() == pytest.approx(0.0)
    assert left[:, 0].max() == pytest.approx(100.0)


def test_the_stock_parser_would_not_do(town: Path) -> None:
    """Every node carries lat=lon=0, so the stock parser collapses the map."""
    from lanelet2.io import Origin, load
    from lanelet2.projection import LocalCartesianProjector

    stock = load(str(town), LocalCartesianProjector(Origin(0.0, 0.0, 0.0)))
    points = np.array([[point.x, point.y] for point in stock.pointLayer])
    assert np.ptp(points, axis=0) == pytest.approx([0.0, 0.0]), (
        "the stock parser is expected to put every node in the same place here"
    )
    assert AUTOWARE_PARSER == "autoware_osm_handler"


# -- the lanes --------------------------------------------------------------


def test_only_drivable_lanelets_become_lanes(scene_map: SceneMap) -> None:
    assert set(scene_map.lanes) == {"200", "201", "202", "203", "204"}
    assert "205" not in scene_map.lanes, "the crosswalk is a layer, not a lane"


def test_a_lane_polygon_runs_up_one_bound_and_back(scene_map: SceneMap) -> None:
    polygon = scene_map.polygon("200")
    assert polygon.shape[1] == 2
    assert polygon[:, 1].min() == pytest.approx(-1.75)
    assert polygon[:, 1].max() == pytest.approx(1.75)


def test_the_centerline_runs_between_the_bounds(scene_map: SceneMap) -> None:
    centre = scene_map.centerline("200")
    assert centre[:, 1] == pytest.approx(0.0, abs=1e-6)


def test_topology_comes_from_the_routing_graph(scene_map: SceneMap) -> None:
    assert scene_map.successors("200") == ["202"]
    assert scene_map.successors("201") == ["203"]
    assert set(scene_map.neighbours("200")) == {"201"}
    assert "204" not in scene_map.neighbours("201"), "the oncoming carriageway is not beside it"


def test_lanes_at_finds_the_lane_under_a_point(scene_map: SceneMap) -> None:
    assert scene_map.lanes_at(np.array([50.0, 0.0, 0.0]), 0.0)[0] == "200"
    assert scene_map.lanes_at(np.array([50.0, 3.5, 0.0]), 0.0)[0] == "201"
    # Heading the other way, the same place belongs to no same-direction lane.
    assert scene_map.lanes_at(np.array([50.0, 0.0, 0.0]), np.pi) == []
    # Far from any lane.
    assert scene_map.lanes_at(np.array([50.0, 60.0, 0.0]), 0.0) == []


# -- the layers and the rasters ---------------------------------------------


def test_layers_carry_what_nuplan_draws(scene_map: SceneMap) -> None:
    layers = scene_map.layers
    assert len(layers.drivable_area) >= len(scene_map.lanes)
    assert len(layers.crosswalk) == 1
    assert len(layers.stop_line) == 1, "one segment, widened to a quad"
    assert len(layers.intersection) == 1, "the lanelet tagged turn_direction"
    assert len(layers.lane_centerlines) == len(scene_map.lanes)
    assert len(layers.lane_boundaries) == 2 * len(scene_map.lanes)


def test_map_context_is_the_training_raster(scene_map: SceneMap) -> None:
    context, valid = scene_map.map_context((50.0, 0.0, 0.0))
    assert context.shape == (MAP_CHANNEL_COUNT, GEOMETRY.height_px, GEOMETRY.width_px)
    assert context.dtype == np.float32
    assert valid
    assert context[MapChannel.DRIVABLE_AREA].any()
    assert context[MapChannel.CROSSWALK].any()
    assert context[MapChannel.STOP_LINE].any()
    assert context[MapChannel.INTERSECTION].any()


def test_the_route_corridor_is_the_carriageway(scene_map: SceneMap) -> None:
    route = np.stack(
        [np.linspace(20.0, 90.0, 36), np.zeros(36), np.zeros(36)], axis=1
    )
    lanes = scene_map.roadblock_lanes(route, np.array([30.0, 0.0]))
    assert {"200", "201"} <= lanes, "the route's lane and its neighbour"
    assert "204" not in lanes, "not the oncoming carriageway"

    mask, valid = scene_map.route_mask(route, route[-1, :2], (30.0, 0.0, 0.0))
    assert mask.shape == (2, GEOMETRY.height_px, GEOMETRY.width_px)
    assert valid
    assert mask[0].any(), "the corridor"
    assert mask[1].any(), "the goal"


# -- the policy's cache -----------------------------------------------------


class _MapFiles:
    def __init__(self, path: Path) -> None:
        self.path = path


def test_scene_maps_reads_each_map_once(town: Path) -> None:
    maps = SceneMaps()
    assert maps.of(None) is None
    first = maps.of(_MapFiles(town))
    assert first is not None
    assert maps.of(_MapFiles(town)) is first


def test_a_map_that_cannot_be_read_leaves_the_model_camera_only(tmp_path: Path) -> None:
    broken = tmp_path / "broken.osm"
    broken.write_text("<osm version='0.6'></osm>", encoding="utf-8")
    assert SceneMaps().of(_MapFiles(broken)) is None
