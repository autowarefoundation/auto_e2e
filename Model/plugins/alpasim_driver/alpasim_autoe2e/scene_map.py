"""Map context and route mask from the scene's HD map, as in nuPlan training.

AlpaSim loads each scene's HD map from its USDZ as a trajdata ``VectorMap`` in
the scene's local frame, the frame of the ego poses. The driver opens the same
USDZ (the AlpaSim patch passes the scene id) and turns it into the lanes and
layers :mod:`sim_observation.navigation` draws, the input contract shared with
the CARLA plugin, so the model sees the inputs it was trained on:

* map context: lanes stand in for nuPlan's roadblocks in the drivable area,
  lane centerlines and edges are the lane features, wait lines the stop lines.
  The NuRec maps carry no intersection areas, so that channel stays empty.
* route channel 0: nuPlan draws the route's roadblocks. Here the lanes under
  the route AlpaSim sends, together with their side-by-side neighbours, form
  the roadblocks.
* route channel 1: the nuPlan mission goal is where the logged drive ends;
  here it is the end of the recorded ego trajectory.

What is particular to AlpaSim is the trajdata vector map: the lane lookup is
its ``get_current_lane``, so the corridor is picked with the scene's own
spatial index.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sim_observation.navigation import (
    STOP_LINE_HALF_WIDTH_M,
    NavigationMapLayers,
    lane_polygon,
    map_context,
    roadblock_lanes,
    route_mask,
    segment_quads,
)

logger = logging.getLogger(__name__)

SCENE_ROOT = Path("/mnt/nre-data")
"""Where the driver config mounts AlpaSim's scene cache in the driver container."""

_LANE_SEARCH_RADIUS_M = 4.0
_LANE_SEARCH_HEADING_RAD = np.pi / 4


def _edge_xy(edge: Any) -> np.ndarray | None:
    return None if edge is None else edge.xy


@dataclasses.dataclass(frozen=True)
class SceneMap:
    """One scene's map primitives, in the scene's local frame.

    A :class:`~sim_observation.navigation.LaneNetwork` over the scene's
    trajdata vector map.
    """

    lanes: dict[str, Any]
    lane_polygons: dict[str, np.ndarray]
    layers: NavigationMapLayers
    destination_xy: np.ndarray
    vector_map: Any

    @classmethod
    def from_vector_map(cls, vector_map: Any, destination_xy: np.ndarray) -> SceneMap:
        from trajdata.maps.vec_map_elements import MapElementType

        elements = vector_map.elements
        lanes = dict(elements.get(MapElementType.ROAD_LANE, {}))
        lane_polygons = {
            lane_id: lane_polygon(lane.center.xy, _edge_xy(lane.left_edge), _edge_xy(lane.right_edge))
            for lane_id, lane in lanes.items()
        }
        road_areas = [
            area.exterior_polygon.xy
            for area in elements.get(MapElementType.ROAD_AREA, {}).values()
        ]
        layers = NavigationMapLayers(
            drivable_area=[*lane_polygons.values(), *road_areas],
            crosswalk=[
                crosswalk.polygon.xy
                for crosswalk in elements.get(MapElementType.PED_CROSSWALK, {}).values()
            ],
            stop_line=[
                quad
                for wait_line in elements.get(MapElementType.WAIT_LINE, {}).values()
                for quad in segment_quads(wait_line.polyline.xy, STOP_LINE_HALF_WIDTH_M)
            ],
            lane_centerlines=[lane.center.xy for lane in lanes.values()],
            lane_boundaries=[
                edge.xy
                for lane in lanes.values()
                for edge in (lane.left_edge, lane.right_edge)
                if edge is not None
            ],
        )
        return cls(
            lanes=lanes,
            lane_polygons=lane_polygons,
            layers=layers,
            destination_xy=np.asarray(destination_xy, dtype=np.float64)[:2],
            vector_map=vector_map,
        )

    # -- LaneNetwork --------------------------------------------------------

    def __contains__(self, lane_id: str) -> bool:
        return lane_id in self.lanes

    def centerline(self, lane_id: str) -> np.ndarray:
        return np.asarray(self.lanes[lane_id].center.xy)

    def polygon(self, lane_id: str) -> np.ndarray:
        return self.lane_polygons[lane_id]

    def successors(self, lane_id: str) -> Sequence[str]:
        return list(self.lanes[lane_id].next_lanes)

    def neighbours(self, lane_id: str) -> Sequence[str]:
        lane = self.lanes[lane_id]
        return list(lane.adj_lanes_left | lane.adj_lanes_right)

    def lanes_at(self, point_xyz: np.ndarray, heading: float) -> Sequence[str]:
        return [
            lane.id
            for lane in self.vector_map.get_current_lane(
                np.r_[point_xyz, heading],
                max_dist=_LANE_SEARCH_RADIUS_M,
                max_heading_error=_LANE_SEARCH_HEADING_RAD,
            )
        ]

    # -- the model's rasters ------------------------------------------------

    def map_context(self, reference_pose: tuple[float, float, float]) -> tuple[np.ndarray, bool]:
        return map_context(self.layers, reference_pose)

    def roadblock_lanes(self, route_xyz: np.ndarray, ego_xy: np.ndarray) -> set[str]:
        return roadblock_lanes(self, route_xyz, ego_xy)

    def route_mask(
        self, route_xyz: np.ndarray, reference_pose: tuple[float, float, float]
    ) -> tuple[np.ndarray, bool]:
        return route_mask(self, route_xyz, self.destination_xy, reference_pose)


class SceneMaps:
    """Scene id to ``SceneMap``, loaded once per scene from the USDZ under ``root``."""

    def __init__(self, root: Path = SCENE_ROOT) -> None:
        self.root = root
        self._maps: dict[str, SceneMap | None] = {}

    def get(self, scene_id: str) -> SceneMap | None:
        if scene_id not in self._maps:
            self._maps[scene_id] = self._load(scene_id)
        return self._maps[scene_id]

    def _load(self, scene_id: str) -> SceneMap | None:
        artifact = find_artifact(self.root, scene_id)
        if artifact is None or artifact.map is None:
            logger.warning("AutoE2E driver: no HD map for scene %r under %s", scene_id, self.root)
            return None
        logger.info("AutoE2E driver: HD map of %s from %s", scene_id, artifact.source)
        return SceneMap.from_vector_map(artifact.map, artifact.rig.trajectory.positions[-1])


def find_artifact(root: Path, scene_id: str) -> Any | None:
    """The AlpaSim ``Artifact`` of ``scene_id`` among the USDZ files under ``root``."""
    from alpasim_utils.artifact import Artifact

    for path in sorted(root.rglob("*.usdz")):
        artifact = Artifact(str(path))
        if artifact.scene_id == scene_id:
            return artifact
    return None


__all__ = ["SceneMap", "SceneMaps", "find_artifact"]
