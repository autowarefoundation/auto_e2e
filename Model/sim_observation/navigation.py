"""The map context and route mask, from whatever HD map a simulator has.

The model is trained on the nuPlan pack's navigation rasters, so a closed loop
has to redraw them with the same rasterizer (``data_parsing/nuplan/targets.py``)
from the map its simulator carries:

* map context: the drivable area, crosswalks and stop lines, and the lane
  centrelines, edges and direction of the lanes around the ego;
* route channel 0: the roadblocks under the route, which here are the lanes the
  route runs through together with their same-carriageway neighbours;
* route channel 1: a heatmap of the mission goal.

The maps themselves have nothing in common: AlpaSim loads a trajdata
``VectorMap`` out of the scene's USDZ, while an ACS scenario writes a Lanelet2
map beside the OpenDRIVE its town was built from. What they do share is how a
route becomes a corridor and how both become the model's rasters, and that is
what lives here. A plugin supplies its map as a :class:`LaneNetwork` and the
layers to draw; everything downstream of that is one definition.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from data_parsing.nuplan.targets import (
    NavigationMapLayers,
    destination_heatmap,
    global_to_ego,
    rasterize_navigation_map,
    rasterize_polygons,
)
from navigation.geometry import AUTOE2E_NAVIGATION_GEOMETRY, ROUTE_CHANNEL_COUNT

__all__ = [
    "LANE_WIDTH_WITHOUT_EDGES_M",
    "NavigationMapLayers",
    "ROUTE_AHEAD_M",
    "STOP_LINE_HALF_WIDTH_M",
    "TRAVELLED_PATH_M",
    "LaneNetwork",
    "lane_direction",
    "lane_polygon",
    "map_context",
    "roadblock_lanes",
    "route_mask",
    "segment_quads",
    "travelled_path",
]

STOP_LINE_HALF_WIDTH_M = 0.25
"""nuPlan stop lines are polygons; a map's wait or stop lines are polylines."""

LANE_WIDTH_WITHOUT_EDGES_M = 3.7
"""Width given to a lane without both edges, as AlpaSim's offroad metric does."""

ROUTE_AHEAD_M = 120.0
"""nuPlan draws the whole route; the raster reaches 120 m ahead of the ego."""

TRAVELLED_PATH_M = 60.0
"""How far behind the ego the route corridor reaches: the raster's rear extent."""

_LANE_SEARCH_RADIUS_M = 4.0
"""How far from a route point a lane may be to count as carrying it."""

_LANE_SEARCH_HEADING_RAD = np.pi / 4
"""How far a lane's heading may differ from the route's at that point."""


class LaneNetwork(Protocol):
    """The lane queries the route corridor needs, over a simulator's own map.

    Coordinates are in the frame the rasterizer draws in: the simulator's local
    frame, the one its ego poses and its route are expressed in.
    """

    def __contains__(self, lane_id: str) -> bool:
        """Whether the network holds this lane."""

    def centerline(self, lane_id: str) -> np.ndarray:
        """``[N, 2]`` centreline, in driving direction."""

    def polygon(self, lane_id: str) -> np.ndarray:
        """``[M, 2]`` outline of the lane's surface."""

    def successors(self, lane_id: str) -> Sequence[str]:
        """The lanes that follow this one."""

    def neighbours(self, lane_id: str) -> Sequence[str]:
        """The lanes beside this one, left and right, of either direction."""

    def lanes_at(self, point_xyz: np.ndarray, heading: float) -> Sequence[str]:
        """The lanes carrying a route point heading ``heading``.

        Within :data:`_LANE_SEARCH_RADIUS_M` and
        :data:`_LANE_SEARCH_HEADING_RAD` of it, nearest first.
        """


# -- map primitives ---------------------------------------------------------


def lane_polygon(
    centerline_xy: np.ndarray,
    left_edge_xy: np.ndarray | None,
    right_edge_xy: np.ndarray | None,
) -> np.ndarray:
    """``[M, 2]`` outline of a lane, from its edges where it has both.

    A lane missing an edge is the centreline widened to
    :data:`LANE_WIDTH_WITHOUT_EDGES_M`.
    """
    if left_edge_xy is not None and right_edge_xy is not None:
        return np.concatenate([left_edge_xy, right_edge_xy[::-1]])
    import shapely

    widened = shapely.LineString(centerline_xy).buffer(LANE_WIDTH_WITHOUT_EDGES_M / 2)
    return np.asarray(widened.exterior.coords)[:-1]


def segment_quads(polyline_xy: np.ndarray, half_width_m: float) -> list[np.ndarray]:
    """One quad per segment of a polyline, ``half_width_m`` to each side.

    Stop lines are polygons in the nuPlan rasterizer; a map that states them as
    polylines reaches it through this.
    """
    quads = []
    for start, end in zip(polyline_xy[:-1], polyline_xy[1:]):
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length <= 1e-6:
            continue
        normal = np.array([-direction[1], direction[0]]) / length * half_width_m
        quads.append(np.stack([start + normal, end + normal, end - normal, start - normal]))
    return quads


def lane_direction(centerline_xy: np.ndarray) -> np.ndarray:
    """Unit vector from a lane's first to its last centreline point."""
    delta = np.asarray(centerline_xy)[-1] - np.asarray(centerline_xy)[0]
    return delta / max(float(np.linalg.norm(delta)), 1e-6)


# -- the ego's own past -----------------------------------------------------


def travelled_path(
    position_at: Callable[[int], np.ndarray],
    t0_us: int,
    start_us: int,
    step_us: int = 200_000,
    spacing_m: float = 4.0,
) -> np.ndarray:
    """``[N, 3]`` ego positions behind ``t0``, oldest first, up to 60 m back.

    nuPlan training draws every roadblock of the route, including those behind
    the ego, while a simulator's route starts at the ego; the ego's own past
    fills in the part behind. ``position_at`` gives the ego position at a time
    in microseconds, and ``start_us`` is the oldest time it can be asked for.
    """
    points: list[np.ndarray] = []
    travelled, time_us = 0.0, t0_us
    previous = np.asarray(position_at(t0_us), dtype=np.float64)
    while time_us > start_us and travelled < TRAVELLED_PATH_M:
        time_us = max(time_us - step_us, start_us)
        point = np.asarray(position_at(time_us), dtype=np.float64)
        travelled += float(np.linalg.norm(point[:2] - previous[:2]))
        if not points or np.linalg.norm(point[:2] - points[-1][:2]) >= spacing_m:
            points.append(point)
        previous = point
    return np.array(points[::-1]).reshape(-1, 3)


# -- the rasters ------------------------------------------------------------


def map_context(
    layers: NavigationMapLayers, reference_pose: tuple[float, float, float]
) -> tuple[np.ndarray, bool]:
    """``[14, H, W]`` map context and ``map_valid``, as nuPlan training draws them."""
    return rasterize_navigation_map(layers, reference_pose, AUTOE2E_NAVIGATION_GEOMETRY)


def route_headings(route_xyz: np.ndarray) -> np.ndarray:
    """The heading at every route point, from the step that leaves it."""
    delta = np.diff(route_xyz[:, :2], axis=0)
    headings = np.arctan2(delta[:, 1], delta[:, 0]) if len(delta) else np.zeros(1)
    return np.r_[headings, headings[-1]]


def roadblock_lanes(
    network: LaneNetwork, route_xyz: np.ndarray, ego_xy: np.ndarray
) -> set[str]:
    """Lanes under the route that point along it, extended to the raster's reach,
    plus their same-direction neighbours.

    ``route_xyz`` is the travelled path behind the ego followed by the route
    ahead, all in the local frame; ``ego_xy`` is the ego's position.

    nuPlan roadblocks group the lanes of one carriageway, so a neighbour that
    points the other way, or a lane crossing the route, is left out. A route
    point with no such lane within 4 m adds nothing.
    """
    if len(route_xyz) == 0:
        return set()
    headings = route_headings(route_xyz)
    pending = [
        lane_id
        for point, heading in zip(route_xyz, headings)
        for lane_id in network.lanes_at(point, float(heading))
    ]
    # Ahead, extend past the route's end to the raster's reach while the
    # successor is unique; beyond a fork the route is unknown.
    chain = list(dict.fromkeys(pending))
    last = list(network.lanes_at(route_xyz[-1], float(headings[-1])))
    while len(last) == 1 and last[0] in network:
        successors = [n for n in network.successors(last[0]) if n in network]
        if len(successors) != 1 or successors[0] in chain:
            break
        centre = network.centerline(successors[0])
        if float(np.min(np.linalg.norm(centre - ego_xy, axis=1))) > ROUTE_AHEAD_M:
            break
        chain.append(successors[0])
        last = successors

    selected: set[str] = set()
    pending = chain
    while pending:
        lane_id = pending.pop()
        if lane_id in selected or lane_id not in network:
            continue
        selected.add(lane_id)
        direction = lane_direction(network.centerline(lane_id))
        pending.extend(
            neighbour
            for neighbour in network.neighbours(lane_id)
            if neighbour in network
            and lane_direction(network.centerline(neighbour)) @ direction > 0.0
        )
    return selected


def route_mask(
    network: LaneNetwork,
    route_xyz: np.ndarray,
    destination_xy: np.ndarray,
    reference_pose: tuple[float, float, float],
) -> tuple[np.ndarray, bool]:
    """``[2, H, W]`` route target and ``route_valid``, as nuPlan training builds them.

    ``route_xyz``: the travelled path behind the ego and the route ahead, in the
    local frame. The destination channel does not depend on the route, as in
    training.
    """
    geometry = AUTOE2E_NAVIGATION_GEOMETRY
    mask = np.zeros((ROUTE_CHANNEL_COUNT, geometry.height_px, geometry.width_px), np.float32)
    corridor = [
        network.polygon(lane_id)
        for lane_id in sorted(roadblock_lanes(network, route_xyz, np.asarray(reference_pose[:2])))
    ]
    if corridor:
        mask[0] = rasterize_polygons(corridor, reference_pose, geometry)
    goal = global_to_ego(np.asarray(destination_xy, dtype=np.float64)[None, :2], reference_pose)[0]
    mask[1], destination_valid = destination_heatmap(goal, geometry)
    return mask, bool(corridor) or destination_valid
