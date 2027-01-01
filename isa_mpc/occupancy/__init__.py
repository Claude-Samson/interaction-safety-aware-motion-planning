"""Layer 2-A: Multi-modal temporal occupancy tubes & convex polygon geometry."""

from isa_mpc.occupancy.multimodal_occupancy import (
    MultiModalOccupancyBuilder,
    OccupancyBuilderConfig,
    compare_multimodal_vs_single_aabb_area,
)
from isa_mpc.occupancy.polygon_occupancy import (
    convex_hull_2d,
    ellipse_polygon_2d,
    inflate_vehicle_with_covariance,
    oriented_box_polygon,
    polygon_area,
    polygon_min_distance,
    polygons_intersect,
    swept_convex_hull,
)

__all__ = [
    "MultiModalOccupancyBuilder",
    "OccupancyBuilderConfig",
    "compare_multimodal_vs_single_aabb_area",
    "convex_hull_2d",
    "ellipse_polygon_2d",
    "inflate_vehicle_with_covariance",
    "oriented_box_polygon",
    "polygon_area",
    "polygon_min_distance",
    "polygons_intersect",
    "swept_convex_hull",
]
