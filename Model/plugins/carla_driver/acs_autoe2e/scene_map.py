"""Map context and route mask from the scenario's Lanelet2 map, as in nuPlan training.

An ACS run writes a map set per town under ``driver.map_dir``, converted from the
town's OpenDRIVE; :class:`carla_driver_interface.hdmap.MapFiles` opens one and points
at its Lanelet2 file. The policy reads that map and turns it into the lanes and layers
:mod:`sim_observation.navigation` draws, the input contract shared with the AlpaSim
plugin, so the model sees the inputs it was trained on:

* map context: the road lanelets stand in for nuPlan's roadblocks in the drivable
  area, their bounds and centrelines are the lane features, crosswalk lanelets the
  crosswalks, and the lanelets Autoware marks with ``turn_direction`` the
  intersections.
* route channel 0: the lanelets under the route ACS sends, together with their
  same-carriageway neighbours, form nuPlan's roadblocks.
* route channel 1: the mission goal is the route's last waypoint, which ACS rolls
  forward as the ego drives.

What is particular to ACS is the map's frame. Lanelet2 states its geometry twice: as
WGS84 on every node and, for a map in a simulator's or a vehicle's own frame, as
``local_x`` / ``local_y`` tags. Only the latter is the ``local`` frame of the ego
poses and the route -- ACS settled that in autoware_carla_scenario#285 -- so the map
is read through Autoware's parser, which is what reads those tags. Its topology (what
follows what, what lies beside what) is then Lanelet2's own routing graph.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sim_observation.navigation import (
    STOP_LINE_HALF_WIDTH_M,
    NavigationMapLayers,
    map_context,
    roadblock_lanes,
    route_mask,
    segment_quads,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUTOWARE_PARSER",
    "CROSSWALK_SUBTYPES",
    "DRIVABLE_SUBTYPES",
    "SceneMap",
    "SceneMaps",
    "load_lanelet2_map",
]

AUTOWARE_PARSER = "autoware_osm_handler"
"""Lanelet2's Autoware parser: the one that reads ``local_x`` / ``local_y``."""

DRIVABLE_SUBTYPES = frozenset({"road", "highway", "road_shoulder", "play_street"})
"""Lanelet subtypes the ego may drive on, as Autoware's traffic rules read them."""

CROSSWALK_SUBTYPES = frozenset({"crosswalk", "walkway"})
"""Lanelet subtypes that are nuPlan crosswalks."""

_STOP_LINE_TYPES = frozenset({"stop_line"})
"""``way`` types that are nuPlan stop lines."""

_LANE_SEARCH_RADIUS_M = 4.0
_LANE_SEARCH_HEADING_RAD = np.pi / 4


def load_lanelet2_map(path: str | Path) -> tuple[Any, Any]:
    """A Lanelet2 map in its ``local`` frame, and its routing graph.

    Read through ``autoware_osm_handler``, the parser that takes a node's position
    from its ``local_x`` / ``local_y`` tags. The stock parser projects the WGS84 the
    file also carries, which for a simulator's map is a placeholder: reading
    Town10HD_Opt that way puts every node in the same place.
    """
    from lanelet2.io import Origin, load
    from lanelet2.projection import LocalCartesianProjector
    from lanelet2.routing import RoutingGraph
    from lanelet2.traffic_rules import Locations, Participants, create

    # The projector is still required and still unused: the parser replaces what it
    # produces. A local Cartesian one at the null island keeps it cheap and defined.
    try:
        lanelet_map = load(str(path), LocalCartesianProjector(Origin(0.0, 0.0, 0.0)),
                           parser=AUTOWARE_PARSER)
    except TypeError as error:
        raise RuntimeError(
            "AutoE2E needs a Lanelet2 binding that can name the Autoware parser "
            f"(lanelet2.io.load(..., parser={AUTOWARE_PARSER!r})); the installed one "
            f"cannot ({error}). Install simple-lanelet2 >= 1.4."
        ) from error
    rules = create(Locations.Germany, Participants.Vehicle)
    return lanelet_map, RoutingGraph(lanelet_map, rules)


def _xy(linestring: Any) -> np.ndarray:
    """``[N, 2]`` of a Lanelet2 linestring."""
    return np.array([[point.x, point.y] for point in linestring], dtype=np.float64)


def _attribute(primitive: Any, key: str, default: str = "") -> str:
    attributes = primitive.attributes
    try:
        return str(attributes[key]) if key in attributes else default
    except (KeyError, TypeError):
        return default


@dataclass
class SceneMap:
    """The scenario's map, as a :class:`~sim_observation.navigation.LaneNetwork`.

    Built once per map: a scenario drives one town, and every prediction draws the
    same primitives from a different pose.
    """

    lanes: dict[str, Any]
    """Drivable lanelet id to the Lanelet2 lanelet."""
    lane_polygons: dict[str, np.ndarray]
    lane_centerlines: dict[str, np.ndarray]
    layers: NavigationMapLayers
    graph: Any
    _lane_ids: list[str] = field(default_factory=list)
    _points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    _point_lane: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    _point_heading: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # -- building -----------------------------------------------------------

    @classmethod
    def from_file(cls, path: str | Path) -> SceneMap:
        """Read a Lanelet2 file and build the scene's map from it."""
        lanelet_map, graph = load_lanelet2_map(path)
        return cls.from_lanelet2(lanelet_map, graph)

    @classmethod
    def from_lanelet2(cls, lanelet_map: Any, graph: Any) -> SceneMap:
        lanes: dict[str, Any] = {}
        lane_polygons: dict[str, np.ndarray] = {}
        lane_centerlines: dict[str, np.ndarray] = {}
        crosswalks: list[np.ndarray] = []
        intersections: list[np.ndarray] = []
        boundaries: list[np.ndarray] = []
        for lanelet in lanelet_map.laneletLayer:
            subtype = _attribute(lanelet, "subtype")
            left, right = _xy(lanelet.leftBound), _xy(lanelet.rightBound)
            outline = np.concatenate([left, right[::-1]])
            if subtype in CROSSWALK_SUBTYPES:
                crosswalks.append(outline)
                continue
            if subtype not in DRIVABLE_SUBTYPES:
                continue
            lane_id = str(lanelet.id)
            lanes[lane_id] = lanelet
            lane_polygons[lane_id] = outline
            lane_centerlines[lane_id] = _xy(lanelet.centerline)
            boundaries += [left, right]
            if _attribute(lanelet, "turn_direction"):
                intersections.append(outline)
        stop_lines = [
            quad
            for linestring in lanelet_map.lineStringLayer
            if _attribute(linestring, "type") in _STOP_LINE_TYPES
            for quad in segment_quads(_xy(linestring), STOP_LINE_HALF_WIDTH_M)
        ]
        layers = NavigationMapLayers(
            drivable_area=[*lane_polygons.values(), *intersections],
            intersection=intersections,
            crosswalk=crosswalks,
            stop_line=stop_lines,
            lane_centerlines=list(lane_centerlines.values()),
            lane_boundaries=boundaries,
        )
        scene_map = cls(
            lanes=lanes,
            lane_polygons=lane_polygons,
            lane_centerlines=lane_centerlines,
            layers=layers,
            graph=graph,
        )
        scene_map._index_centerlines()
        logger.info(
            "AutoE2E policy: %d drivable lanelets, %d crosswalks, %d stop lines",
            len(lanes), len(crosswalks), len(stop_lines),
        )
        return scene_map

    def _index_centerlines(self) -> None:
        """Flatten the centrelines into one array, for the lane lookup."""
        self._lane_ids = list(self.lanes)
        points, lane_index, headings = [], [], []
        for index, lane_id in enumerate(self._lane_ids):
            centre = self.lane_centerlines[lane_id]
            step = np.diff(centre, axis=0)
            heading = np.arctan2(step[:, 1], step[:, 0])
            points.append(centre[:-1])
            headings.append(heading)
            lane_index.append(np.full(len(heading), index, dtype=np.int64))
        self._points = np.concatenate(points) if points else np.zeros((0, 2))
        self._point_heading = np.concatenate(headings) if headings else np.zeros(0)
        self._point_lane = (
            np.concatenate(lane_index) if lane_index else np.zeros(0, dtype=np.int64)
        )

    # -- LaneNetwork --------------------------------------------------------

    def __contains__(self, lane_id: str) -> bool:
        return lane_id in self.lanes

    def centerline(self, lane_id: str) -> np.ndarray:
        return self.lane_centerlines[lane_id]

    def polygon(self, lane_id: str) -> np.ndarray:
        return self.lane_polygons[lane_id]

    def successors(self, lane_id: str) -> Sequence[str]:
        return [str(lane.id) for lane in self.graph.following(self.lanes[lane_id])]

    def neighbours(self, lane_id: str) -> Sequence[str]:
        lanelet = self.lanes[lane_id]
        beside = [
            self.graph.left(lanelet),
            self.graph.right(lanelet),
            self.graph.adjacentLeft(lanelet),
            self.graph.adjacentRight(lanelet),
        ]
        return [str(lane.id) for lane in beside if lane is not None]

    def lanes_at(self, point_xyz: np.ndarray, heading: float) -> Sequence[str]:
        """The drivable lanelets carrying a route point, nearest first.

        The lane lookup trajdata gives the AlpaSim plugin, over the centreline
        segments of this map: within 4 m of the point and a quarter turn of its
        heading, as the AlpaSim driver asks for them.
        """
        if not len(self._points):
            return []
        point = np.asarray(point_xyz, dtype=np.float64)[:2]
        distances = np.linalg.norm(self._points - point, axis=1)
        error = np.abs(
            np.arctan2(
                np.sin(self._point_heading - heading), np.cos(self._point_heading - heading)
            )
        )
        near = np.flatnonzero(
            (distances <= _LANE_SEARCH_RADIUS_M) & (error <= _LANE_SEARCH_HEADING_RAD)
        )
        found: dict[str, float] = {}
        for index in near[np.argsort(distances[near])]:
            lane_id = self._lane_ids[int(self._point_lane[index])]
            found.setdefault(lane_id, float(distances[index]))
        return list(found)

    # -- the model's rasters ------------------------------------------------

    def map_context(self, reference_pose: tuple[float, float, float]) -> tuple[np.ndarray, bool]:
        return map_context(self.layers, reference_pose)

    def roadblock_lanes(self, route_xyz: np.ndarray, ego_xy: np.ndarray) -> set[str]:
        return roadblock_lanes(self, route_xyz, ego_xy)

    def route_mask(
        self,
        route_xyz: np.ndarray,
        destination_xy: np.ndarray,
        reference_pose: tuple[float, float, float],
    ) -> tuple[np.ndarray, bool]:
        return route_mask(self, route_xyz, destination_xy, reference_pose)


class SceneMaps:
    """The map of each map set the policy is given, read once per map."""

    def __init__(self) -> None:
        self._maps: dict[str, SceneMap | None] = {}

    def of(self, map_files: Any | None) -> SceneMap | None:
        """The scene map of one :class:`~carla_driver_interface.hdmap.MapFiles`.

        ``None`` where the scenario sends no map, or where its map cannot be read:
        the model then runs on its camera-only track, as it did before ACS sent one.
        """
        if map_files is None:
            return None
        path = Path(map_files.path)
        key = str(path)
        if key not in self._maps:
            self._maps[key] = self._load(path)
        return self._maps[key]

    def _load(self, path: Path) -> SceneMap | None:
        try:
            scene_map = SceneMap.from_file(path)
        except Exception:
            logger.exception("AutoE2E policy: cannot read the Lanelet2 map %s", path)
            return None
        if not scene_map.lanes:
            logger.warning(
                "AutoE2E policy: %s has no drivable lanelet; the model runs camera-only",
                path,
            )
            return None
        logger.info("AutoE2E policy: HD map from %s", path)
        return scene_map
