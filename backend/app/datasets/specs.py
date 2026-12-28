"""Locked ground-truth room specifications for all four benchmark datasets.

Coordinates strictly follow contracts/CONTRACTS.md:
- Right-handed Cartesian coordinate system
- +Y up, units in meters
- Floor plane strictly at Y = 0.0
- Room bounding box centered on (X = 0.0, Z = 0.0)
- Polygon vertices ordered so edge (dx, dz) has inward normal (-dz, 0, dx) / len
  (clockwise when viewed from +Y looking down).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class OpeningSpec:
    opening_id: str
    opening_type: Literal["window", "door"]
    wall_index: int
    offset_along_wall_m: float
    width_m: float
    height_m: float
    sill_height_m: float
    style: str = "standard"


@dataclass(frozen=True)
class FurnitureBoxPart:
    """Axis-aligned box part relative to furniture center_xyz with material key."""

    offset_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    material: str


@dataclass(frozen=True)
class FurnitureSpec:
    object_id: str
    label: str
    category: str
    center_xyz: tuple[float, float, float]
    dimensions_xyz: tuple[float, float, float]
    yaw_rad: float
    material: str
    parts: tuple[FurnitureBoxPart, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class WallArtSpec:
    wall_index: int
    offset_along_wall_m: float
    center_y_m: float
    width_m: float
    height_m: float
    palette: str


@dataclass(frozen=True)
class RugSpec:
    center_xz: tuple[float, float]
    size_xz: tuple[float, float]
    material: str


@dataclass(frozen=True)
class RoomSpec:
    dataset_id: str
    name: str
    description: str
    layout_type: Literal["rectangular", "l_shaped"]
    floor_polygon_xz: tuple[tuple[float, float], ...]
    ceiling_height_m: float
    floor_area_m2: float
    perimeter_m: float
    volume_m3: float
    floor_material: str
    wall_material: str
    ceiling_material: str
    trim_color_rgb: tuple[float, float, float]
    wall_labels: tuple[str, ...]
    openings: tuple[OpeningSpec, ...]
    furniture: tuple[FurnitureSpec, ...]
    wall_art: tuple[WallArtSpec, ...] = ()
    rugs: tuple[RugSpec, ...] = ()
    camera_positions: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()


def _living_room_cameras() -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    # 12 cameras covering full 360 deg + corners at realistic eye height 1.40-1.50 m
    return (
        ((0.0, 1.45, -1.60), (0.0, 1.15, 2.10)),     # 0: looking south at window & sofa
        ((-1.95, 1.45, -1.45), (0.80, 1.00, 1.10)),  # 1: NW corner looking SE
        ((1.95, 1.45, -1.45), (-0.80, 1.00, 1.10)),  # 2: NE corner looking SW
        ((2.10, 1.42, 0.25), (-2.20, 1.10, 0.15)),   # 3: east side looking west (gallery + sofa)
        ((1.95, 1.45, 1.45), (-0.90, 1.15, -1.10)),  # 4: SE corner looking NW (door + media)
        ((0.0, 1.45, 1.55), (0.0, 1.15, -2.10)),     # 5: south looking north (door + media)
        ((-1.95, 1.45, 1.45), (0.90, 1.15, -1.10)),  # 6: SW corner looking NE
        ((-2.10, 1.42, -0.10), (2.20, 1.05, 0.15)),  # 7: west side looking east (armchair + console)
        ((-0.65, 1.48, -0.75), (1.80, 0.85, 1.35)),  # 8: center-NW looking at coffee table/window
        ((0.85, 1.48, -0.60), (-1.40, 0.85, 1.25)),  # 9: center-NE looking at sofa/table
        ((0.55, 1.50, 0.85), (-1.65, 1.10, -1.55)),  # 10: center-SE looking at NW media wall
        ((-0.75, 1.50, 0.85), (1.60, 1.10, -1.65)),  # 11: center-SW looking at NE entry door
    )


def _kitchen_cameras() -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    # L-shaped room: x in [-2.8, 2.8], z in [-2.3, 2.3], NE cutout x in [0.6, 2.8], z in [-2.3, -0.5]
    return (
        ((-2.25, 1.48, -1.75), (0.30, 1.05, 1.20)),   # 0: NW corner looking SE across kitchen
        ((-1.15, 1.48, -1.80), (-0.90, 1.05, 1.60)),  # 1: N alcove looking S at island & cabinets
        ((0.15, 1.46, -1.75), (-1.40, 1.10, 0.90)),   # 2: N inner corner looking SW
        ((0.05, 1.45, -0.15), (2.40, 1.15, 1.10)),    # 3: center looking E into dining alcove
        ((2.20, 1.48, 0.10), (-1.20, 1.05, 0.65)),    # 4: E dining wing looking W across island
        ((2.25, 1.48, 1.75), (-1.40, 1.10, -0.60)),   # 5: SE corner looking NW at re-entrant corner
        ((0.20, 1.46, 1.85), (-0.80, 1.15, -1.80)),   # 6: S center looking N at cabinets & window
        ((-2.20, 1.48, 1.80), (0.40, 1.05, -0.90)),   # 7: SW corner looking NE at re-entrant wall
        ((-2.25, 1.46, 0.10), (1.90, 1.00, 0.95)),    # 8: W side looking E past island to dining
        ((-0.30, 1.45, 0.60), (-2.30, 1.10, -1.20)),  # 9: center looking NW at fridge & range wall
        ((1.35, 1.48, 1.75), (1.50, 1.10, -0.45)),    # 10: S dining looking N at garden window
        ((0.15, 1.46, -0.95), (-2.35, 1.10, 0.85)),   # 11: alcove looking SW at doorway & cabinets
    )


def _bedroom_cameras() -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    # x in [-2.4, 2.4], z in [-1.95, 1.95], height 2.65
    return (
        ((0.0, 1.42, -1.45), (0.0, 1.05, 1.95)),     # 0: N looking S at balcony glass door
        ((-1.85, 1.42, -1.35), (0.70, 0.95, 0.90)),  # 1: NW looking SE
        ((1.85, 1.42, -1.35), (-0.70, 0.95, 0.90)),  # 2: NE looking SW
        ((1.85, 1.40, 0.05), (-2.10, 1.05, 0.0)),    # 3: E side looking W at bed & headboard
        ((1.85, 1.42, 1.35), (-0.85, 1.00, -0.95)),  # 4: SE looking NW at bed & wardrobe
        ((0.0, 1.42, 1.45), (0.0, 1.05, -1.95)),     # 5: S looking N at wardrobe & door
        ((-1.35, 1.42, 1.50), (0.85, 1.00, -0.95)),  # 6: SW looking NE at wardrobe & nightstand
        ((-1.75, 1.40, -0.05), (2.20, 1.05, 0.15)),  # 7: W side looking E across bed to glass door
        ((0.55, 1.45, -0.75), (-1.55, 0.80, 0.45)),  # 8: center-NE looking at bed
        ((-0.45, 1.45, -0.70), (1.70, 0.95, 1.25)),  # 9: center-NW looking at balcony door
        ((0.65, 1.45, 0.75), (-1.65, 0.85, -0.60)),  # 10: center-SE looking at bed & nightstand
        ((-0.65, 1.45, 0.85), (1.35, 1.15, -1.55)),  # 11: center-SW looking at wardrobe & entry
    )


def _corner_studio_cameras() -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    # 5.50 x 4.10 x 2.90 m: x in [-2.75, 2.75], z in [-2.05, 2.05], height 2.90
    return (
        ((0.15, 1.45, -1.50), (0.15, 1.25, 2.05)),     # 0: N looking S straight at wide south window
        ((-2.05, 1.45, -1.35), (1.65, 1.10, 1.25)),    # 1: NW corner looking SE across studio & both windows
        ((1.95, 1.45, -1.45), (-1.40, 1.00, 1.15)),    # 2: NE corner looking SW at lounge & bookcase
        ((-0.35, 1.45, -0.10), (2.75, 1.25, -0.10)),   # 3: center-W looking E straight at east window & desk
        ((1.90, 1.45, 1.45), (-1.20, 1.15, -1.25)),    # 4: SE corner looking NW at door, art & bookcase
        ((0.10, 1.45, 1.45), (0.10, 1.20, -2.05)),     # 5: S looking N at entry door & botanical print
        ((-1.90, 1.45, 1.45), (1.20, 1.15, -1.15)),    # 6: SW corner looking NE at desk & east window
        ((1.85, 1.45, 0.15), (-2.75, 1.15, 0.10)),     # 7: E side looking W straight at bookcase & lounge
        ((-0.90, 1.48, -0.75), (2.35, 1.00, 1.35)),    # 8: center-NW framing corner dual windows
        ((0.95, 1.48, -0.80), (-1.65, 0.85, 1.15)),    # 9: center-NE framing lounge chair & coffee table
        ((0.65, 1.48, 0.90), (-1.85, 1.15, -1.45)),    # 10: center-SE looking at NW entry door & bookcase
        ((-0.80, 1.48, 0.85), (1.90, 1.10, -1.30)),    # 11: center-SW looking at NE architect desk
    )


MODERN_LIVING_ROOM = RoomSpec(
    dataset_id="modern_living_room",
    name="Modern Living Room",
    description=(
        "Rectangular living room with south daylight window, oak parquet floor, "
        "sectional sofa, coffee table, media console, and accent armchair."
    ),
    layout_type="rectangular",
    floor_polygon_xz=(
        (-2.70, -2.10),
        (2.70, -2.10),
        (2.70, 2.10),
        (-2.70, 2.10),
    ),
    ceiling_height_m=2.80,
    floor_area_m2=22.68,
    perimeter_m=19.20,
    volume_m3=63.50,
    floor_material="oak_parquet",
    wall_material="warm_plaster",
    ceiling_material="matte_ceiling",
    trim_color_rgb=(0.93, 0.92, 0.89),
    wall_labels=("North Entry Wall", "East Gallery Wall", "South Window Wall", "West Feature Wall"),
    openings=(
        OpeningSpec(
            opening_id="door_0",
            opening_type="door",
            wall_index=0,
            offset_along_wall_m=3.75,
            width_m=0.92,
            height_m=2.10,
            sill_height_m=0.0,
            style="paneled_wood",
        ),
        OpeningSpec(
            opening_id="window_0",
            opening_type="window",
            wall_index=2,
            offset_along_wall_m=1.45,
            width_m=2.50,
            height_m=1.45,
            sill_height_m=0.80,
            style="daylight_mullion",
        ),
    ),
    furniture=(
        FurnitureSpec(
            object_id="furniture_sofa_0",
            label="Sectional Sofa",
            category="seating",
            center_xyz=(-1.15, 0.42, 0.30),
            dimensions_xyz=(1.05, 0.84, 2.55),
            yaw_rad=0.0,
            material="woven_linen",
            parts=(
                FurnitureBoxPart((0.0, -0.22, 0.0), (0.98, 0.38, 2.50), "woven_linen"),
                FurnitureBoxPart((-0.34, 0.14, 0.0), (0.28, 0.56, 2.50), "woven_linen_dark"),
                FurnitureBoxPart((0.08, 0.04, -0.78), (0.76, 0.14, 0.80), "cushion_cream"),
                FurnitureBoxPart((0.08, 0.04, 0.0), (0.76, 0.14, 0.80), "cushion_cream"),
                FurnitureBoxPart((0.08, 0.04, 0.78), (0.76, 0.14, 0.80), "cushion_cream"),
                FurnitureBoxPart((0.02, -0.02, -1.16), (0.96, 0.48, 0.18), "woven_linen_dark"),
                FurnitureBoxPart((0.02, -0.02, 1.16), (0.96, 0.48, 0.18), "woven_linen_dark"),
                FurnitureBoxPart((-0.10, 0.24, -0.92), (0.20, 0.34, 0.36), "accent_terracotta"),
                FurnitureBoxPart((-0.10, 0.24, 0.90), (0.20, 0.34, 0.36), "accent_sage"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_coffee_table_1",
            label="Oak Coffee Table",
            category="table",
            center_xyz=(0.05, 0.22, 0.30),
            dimensions_xyz=(0.74, 0.44, 1.28),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, 0.16, 0.0), (0.74, 0.08, 1.28), "oak_solid"),
                FurnitureBoxPart((-0.28, -0.04, -0.52), (0.08, 0.36, 0.08), "walnut_dark"),
                FurnitureBoxPart((0.28, -0.04, -0.52), (0.08, 0.36, 0.08), "walnut_dark"),
                FurnitureBoxPart((-0.28, -0.04, 0.52), (0.08, 0.36, 0.08), "walnut_dark"),
                FurnitureBoxPart((0.28, -0.04, 0.52), (0.08, 0.36, 0.08), "walnut_dark"),
                FurnitureBoxPart((0.0, -0.10, 0.0), (0.58, 0.04, 1.04), "oak_solid"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_media_console_2",
            label="Media Console",
            category="storage",
            center_xyz=(2.18, 0.32, 0.30),
            dimensions_xyz=(0.48, 0.64, 1.85),
            yaw_rad=0.0,
            material="walnut_dark",
            parts=(
                FurnitureBoxPart((0.0, 0.02, 0.0), (0.48, 0.46, 1.85), "walnut_dark"),
                FurnitureBoxPart((-0.24, 0.02, -0.45), (0.02, 0.36, 0.84), "oak_solid"),
                FurnitureBoxPart((-0.24, 0.02, 0.45), (0.02, 0.36, 0.84), "oak_solid"),
                FurnitureBoxPart((0.0, -0.26, -0.78), (0.36, 0.12, 0.08), "brass"),
                FurnitureBoxPart((0.0, -0.26, 0.78), (0.36, 0.12, 0.08), "brass"),
                FurnitureBoxPart((0.06, 0.68, 0.0), (0.08, 0.82, 1.44), "screen_dark"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_armchair_3",
            label="Accent Armchair",
            category="seating",
            center_xyz=(0.05, 0.40, -1.25),
            dimensions_xyz=(0.82, 0.80, 0.80),
            yaw_rad=0.0,
            material="accent_sage",
            parts=(
                FurnitureBoxPart((0.0, -0.18, 0.0), (0.76, 0.34, 0.72), "accent_sage"),
                FurnitureBoxPart((0.0, 0.16, -0.26), (0.76, 0.46, 0.18), "accent_sage"),
                FurnitureBoxPart((-0.34, -0.02, 0.0), (0.10, 0.44, 0.72), "walnut_dark"),
                FurnitureBoxPart((0.34, -0.02, 0.0), (0.10, 0.44, 0.72), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.06, 0.04), (0.62, 0.14, 0.56), "cushion_cream"),
            ),
        ),
    ),
    wall_art=(
        WallArtSpec(wall_index=3, offset_along_wall_m=1.70, center_y_m=1.65, width_m=1.20, height_m=0.82, palette="abstract_warm"),
        WallArtSpec(wall_index=0, offset_along_wall_m=1.60, center_y_m=1.62, width_m=0.85, height_m=1.05, palette="landscape_cool"),
        WallArtSpec(wall_index=1, offset_along_wall_m=0.95, center_y_m=1.60, width_m=0.72, height_m=0.90, palette="minimal_ochre"),
    ),
    rugs=(
        RugSpec(center_xz=(-0.15, 0.30), size_xz=(2.65, 3.00), material="woven_rug_cream"),
    ),
    camera_positions=_living_room_cameras(),
)


L_SHAPED_KITCHEN = RoomSpec(
    dataset_id="l_shaped_kitchen",
    name="L-Shaped Kitchen",
    description=(
        "Six-vertex L-shaped kitchen and dining alcove with Carrara marble island, "
        "matte sage cabinetry, stainless refrigerator, travertine tile floor, and garden window."
    ),
    layout_type="l_shaped",
    # Cutout NE corner: x in [0.60, 2.80], z in [-2.30, -0.50] (2.20 m x 1.80 m)
    # Bounding box: 5.60 m x 4.60 m; Area: 25.76 - 3.96 = 21.80 m2; Perimeter: 20.40 m
    floor_polygon_xz=(
        (-2.80, -2.30),
        (0.60, -2.30),
        (0.60, -0.50),
        (2.80, -0.50),
        (2.80, 2.30),
        (-2.80, 2.30),
    ),
    ceiling_height_m=2.70,
    floor_area_m2=21.80,
    perimeter_m=20.40,
    volume_m3=58.86,
    floor_material="travertine_tile",
    wall_material="offwhite_plaster",
    ceiling_material="matte_ceiling",
    trim_color_rgb=(0.94, 0.94, 0.92),
    wall_labels=(
        "North Alcove Wall",
        "Inner East Return Wall",
        "North Dining Wall",
        "East Dining Wall",
        "South Entry Wall",
        "West Range Wall",
    ),
    openings=(
        OpeningSpec(
            opening_id="window_0",
            opening_type="window",
            wall_index=2,
            offset_along_wall_m=0.40,
            width_m=1.40,
            height_m=1.20,
            sill_height_m=0.95,
            style="garden_window",
        ),
        OpeningSpec(
            opening_id="door_0",
            opening_type="door",
            wall_index=4,
            offset_along_wall_m=3.65,
            width_m=0.90,
            height_m=2.10,
            sill_height_m=0.0,
            style="paneled_wood",
        ),
    ),
    furniture=(
        FurnitureSpec(
            object_id="furniture_cabinet_run_0",
            label="Sage Cabinet Bank",
            category="cabinetry",
            center_xyz=(-2.35, 0.45, -0.35),
            dimensions_xyz=(0.76, 0.90, 3.10),
            yaw_rad=0.0,
            material="cabinet_sage",
            parts=(
                FurnitureBoxPart((0.0, -0.04, 0.0), (0.72, 0.80, 3.06), "cabinet_sage"),
                FurnitureBoxPart((0.02, 0.40, 0.0), (0.76, 0.08, 3.10), "carrara_marble"),
                FurnitureBoxPart((0.36, 0.16, -0.95), (0.03, 0.03, 0.24), "brass"),
                FurnitureBoxPart((0.36, 0.16, 0.0), (0.03, 0.03, 0.24), "brass"),
                FurnitureBoxPart((0.36, 0.16, 0.95), (0.03, 0.03, 0.24), "brass"),
                # Backsplash band behind counter
                FurnitureBoxPart((-0.34, 0.72, 0.0), (0.06, 0.62, 3.08), "subway_tile"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_island_1",
            label="Marble Kitchen Island",
            category="island",
            center_xyz=(-0.70, 0.46, 0.25),
            dimensions_xyz=(1.02, 0.92, 2.05),
            yaw_rad=0.0,
            material="carrara_marble",
            parts=(
                FurnitureBoxPart((0.0, -0.04, 0.0), (0.94, 0.82, 1.96), "cabinet_charcoal"),
                FurnitureBoxPart((0.0, 0.41, 0.0), (1.02, 0.09, 2.05), "carrara_marble"),
                FurnitureBoxPart((0.48, 0.12, -0.52), (0.03, 0.03, 0.22), "brass"),
                FurnitureBoxPart((0.48, 0.12, 0.52), (0.03, 0.03, 0.22), "brass"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_refrigerator_2",
            label="Stainless Refrigerator",
            category="appliance",
            center_xyz=(-0.55, 0.95, -1.82),
            dimensions_xyz=(0.92, 1.90, 0.78),
            yaw_rad=0.0,
            material="brushed_steel",
            parts=(
                FurnitureBoxPart((0.0, 0.0, 0.0), (0.92, 1.90, 0.76), "brushed_steel"),
                FurnitureBoxPart((-0.14, 0.22, 0.40), (0.04, 0.58, 0.04), "cabinet_charcoal"),
                FurnitureBoxPart((0.14, 0.22, 0.40), (0.04, 0.58, 0.04), "cabinet_charcoal"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_dining_table_3",
            label="Dining Table",
            category="table",
            center_xyz=(1.65, 0.38, 0.95),
            dimensions_xyz=(1.45, 0.76, 0.95),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, 0.34, 0.0), (1.45, 0.07, 0.95), "oak_solid"),
                FurnitureBoxPart((-0.60, -0.02, -0.36), (0.08, 0.68, 0.08), "cabinet_charcoal"),
                FurnitureBoxPart((0.60, -0.02, -0.36), (0.08, 0.68, 0.08), "cabinet_charcoal"),
                FurnitureBoxPart((-0.60, -0.02, 0.36), (0.08, 0.68, 0.08), "cabinet_charcoal"),
                FurnitureBoxPart((0.60, -0.02, 0.36), (0.08, 0.68, 0.08), "cabinet_charcoal"),
            ),
        ),
    ),
    wall_art=(
        WallArtSpec(wall_index=3, offset_along_wall_m=1.40, center_y_m=1.55, width_m=0.95, height_m=0.72, palette="minimal_ochre"),
        WallArtSpec(wall_index=1, offset_along_wall_m=0.90, center_y_m=1.52, width_m=0.68, height_m=0.84, palette="abstract_warm"),
    ),
    camera_positions=_kitchen_cameras(),
)


MASTER_BEDROOM = RoomSpec(
    dataset_id="master_bedroom",
    name="Master Bedroom",
    description=(
        "Warm walnut master bedroom with king platform bed, upholstered headboard, "
        "twin oak nightstands, floor-to-ceiling wardrobe, and balcony glass door."
    ),
    layout_type="rectangular",
    floor_polygon_xz=(
        (-2.40, -1.95),
        (2.40, -1.95),
        (2.40, 1.95),
        (-2.40, 1.95),
    ),
    ceiling_height_m=2.65,
    floor_area_m2=18.72,
    perimeter_m=17.40,
    volume_m3=49.61,
    floor_material="walnut_plank",
    wall_material="greige_plaster",
    ceiling_material="matte_ceiling",
    trim_color_rgb=(0.93, 0.91, 0.88),
    wall_labels=("North Wardrobe Wall", "East Window Wall", "South Balcony Wall", "West Bed Wall"),
    openings=(
        OpeningSpec(
            opening_id="door_0",
            opening_type="door",
            wall_index=0,
            offset_along_wall_m=3.45,
            width_m=0.88,
            height_m=2.10,
            sill_height_m=0.0,
            style="paneled_wood",
        ),
        OpeningSpec(
            opening_id="window_0",
            opening_type="window",
            wall_index=2,
            offset_along_wall_m=1.50,
            width_m=1.80,
            height_m=2.15,
            sill_height_m=0.05,
            style="balcony_glass",
        ),
    ),
    furniture=(
        FurnitureSpec(
            object_id="furniture_bed_0",
            label="King Platform Bed",
            category="bed",
            center_xyz=(-1.20, 0.56, 0.10),
            dimensions_xyz=(2.18, 1.12, 1.96),
            yaw_rad=0.0,
            material="linen_duvet",
            parts=(
                FurnitureBoxPart((0.0, -0.34, 0.0), (2.14, 0.28, 1.92), "walnut_dark"),
                FurnitureBoxPart((0.04, -0.10, 0.0), (1.98, 0.24, 1.82), "linen_duvet"),
                FurnitureBoxPart((-0.98, 0.0, 0.0), (0.16, 1.12, 1.96), "woven_linen_dark"),
                FurnitureBoxPart((-0.66, 0.08, -0.46), (0.44, 0.16, 0.68), "cushion_cream"),
                FurnitureBoxPart((-0.66, 0.08, 0.46), (0.44, 0.16, 0.68), "cushion_cream"),
                FurnitureBoxPart((0.46, 0.03, 0.0), (0.98, 0.06, 1.84), "accent_sage"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_nightstand_left_1",
            label="Oak Nightstand Left",
            category="nightstand",
            center_xyz=(-2.00, 0.36, -1.28),
            dimensions_xyz=(0.50, 0.72, 0.52),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, -0.10, 0.0), (0.48, 0.48, 0.50), "oak_solid"),
                FurnitureBoxPart((0.24, -0.02, 0.0), (0.02, 0.03, 0.16), "brass"),
                FurnitureBoxPart((0.0, 0.25, 0.0), (0.14, 0.22, 0.14), "brass"),
                FurnitureBoxPart((0.0, 0.38, 0.0), (0.28, 0.20, 0.28), "lamp_shade"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_nightstand_right_2",
            label="Oak Nightstand Right",
            category="nightstand",
            center_xyz=(-2.00, 0.36, 1.48),
            dimensions_xyz=(0.50, 0.72, 0.52),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, -0.10, 0.0), (0.48, 0.48, 0.50), "oak_solid"),
                FurnitureBoxPart((0.24, -0.02, 0.0), (0.02, 0.03, 0.16), "brass"),
                FurnitureBoxPart((0.0, 0.25, 0.0), (0.14, 0.22, 0.14), "brass"),
                FurnitureBoxPart((0.0, 0.38, 0.0), (0.28, 0.20, 0.28), "lamp_shade"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_wardrobe_3",
            label="Floor-to-Ceiling Wardrobe",
            category="storage",
            center_xyz=(-0.20, 1.24, -1.55),
            dimensions_xyz=(2.10, 2.48, 0.62),
            yaw_rad=0.0,
            material="warm_lacquer",
            parts=(
                FurnitureBoxPart((0.0, 0.0, 0.0), (2.10, 2.48, 0.60), "warm_lacquer"),
                FurnitureBoxPart((-0.50, 0.0, 0.31), (0.03, 2.20, 0.02), "brass"),
                FurnitureBoxPart((0.0, 0.0, 0.31), (0.03, 2.20, 0.02), "brass"),
                FurnitureBoxPart((0.50, 0.0, 0.31), (0.03, 2.20, 0.02), "brass"),
            ),
        ),
    ),
    wall_art=(
        WallArtSpec(wall_index=3, offset_along_wall_m=2.05, center_y_m=1.68, width_m=1.35, height_m=0.72, palette="landscape_cool"),
        WallArtSpec(wall_index=1, offset_along_wall_m=1.95, center_y_m=1.55, width_m=0.80, height_m=1.00, palette="abstract_warm"),
    ),
    rugs=(
        RugSpec(center_xz=(-0.75, 0.10), size_xz=(2.90, 2.75), material="woven_rug_cream"),
    ),
    camera_positions=_bedroom_cameras(),
)


CORNER_SUNLIT_STUDIO = RoomSpec(
    dataset_id="corner_sunlit_studio",
    name="Corner Sunlit Studio",
    description=(
        "Dual-aspect sunlit studio with adjacent east and south daylight windows, "
        "honey-walnut plank floor, architect oak desk, ergonomic lounge chair, "
        "tall timber bookcase, woven rug, and framed botanical print."
    ),
    layout_type="rectangular",
    floor_polygon_xz=(
        (-2.75, -2.05),
        (2.75, -2.05),
        (2.75, 2.05),
        (-2.75, 2.05),
    ),
    ceiling_height_m=2.90,
    floor_area_m2=22.55,
    perimeter_m=19.20,
    volume_m3=65.40,
    floor_material="honey_walnut_plank",
    wall_material="warm_plaster",
    ceiling_material="matte_ceiling",
    trim_color_rgb=(0.94, 0.93, 0.90),
    wall_labels=("North Entry Wall", "East Window Wall", "South Window Wall", "West Bookcase Wall"),
    openings=(
        OpeningSpec(
            opening_id="door_0",
            opening_type="door",
            wall_index=0,
            offset_along_wall_m=0.80,
            width_m=0.92,
            height_m=2.12,
            sill_height_m=0.0,
            style="paneled_wood",
        ),
        OpeningSpec(
            opening_id="window_0",
            opening_type="window",
            wall_index=1,
            offset_along_wall_m=0.95,
            width_m=2.10,
            height_m=1.55,
            sill_height_m=0.78,
            style="daylight_mullion",
        ),
        OpeningSpec(
            opening_id="window_1",
            opening_type="window",
            wall_index=2,
            offset_along_wall_m=1.50,
            width_m=2.30,
            height_m=1.55,
            sill_height_m=0.78,
            style="daylight_mullion",
        ),
    ),
    furniture=(
        FurnitureSpec(
            object_id="furniture_desk_0",
            label="Architect Oak Desk",
            category="table",
            center_xyz=(1.40, 0.38, -0.55),
            dimensions_xyz=(0.82, 0.76, 1.80),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, 0.34, 0.0), (0.82, 0.07, 1.80), "oak_solid"),
                FurnitureBoxPart((-0.34, -0.02, -0.80), (0.07, 0.68, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.34, -0.02, -0.80), (0.07, 0.68, 0.07), "walnut_dark"),
                FurnitureBoxPart((-0.34, -0.02, 0.80), (0.07, 0.68, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.34, -0.02, 0.80), (0.07, 0.68, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.25, 0.0), (0.64, 0.09, 1.56), "walnut_dark"),
                FurnitureBoxPart((-0.33, 0.25, 0.0), (0.02, 0.03, 0.18), "brass"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_lounge_chair_1",
            label="Ergonomic Lounge Chair",
            category="seating",
            center_xyz=(-0.75, 0.42, 0.85),
            dimensions_xyz=(0.84, 0.84, 0.84),
            yaw_rad=0.0,
            material="accent_sage",
            parts=(
                FurnitureBoxPart((0.0, -0.20, 0.0), (0.78, 0.34, 0.74), "accent_sage"),
                FurnitureBoxPart((0.0, 0.16, 0.27), (0.78, 0.50, 0.18), "accent_sage"),
                FurnitureBoxPart((-0.35, -0.02, 0.0), (0.09, 0.44, 0.74), "walnut_dark"),
                FurnitureBoxPart((0.35, -0.02, 0.0), (0.09, 0.44, 0.74), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.05, -0.04), (0.64, 0.14, 0.56), "cushion_cream"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_bookcase_2",
            label="Tall Timber Bookcase",
            category="storage",
            center_xyz=(-2.35, 1.05, -0.20),
            dimensions_xyz=(0.48, 2.10, 1.85),
            yaw_rad=0.0,
            material="walnut_dark",
            parts=(
                FurnitureBoxPart((-0.20, 0.0, 0.0), (0.08, 2.10, 1.85), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.0, -0.89), (0.48, 2.10, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.0, 0.89), (0.48, 2.10, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.0, 1.01, 0.0), (0.48, 0.07, 1.85), "walnut_dark"),
                FurnitureBoxPart((0.0, 0.56, 0.0), (0.44, 0.05, 1.72), "oak_solid"),
                FurnitureBoxPart((0.0, 0.10, 0.0), (0.44, 0.05, 1.72), "oak_solid"),
                FurnitureBoxPart((0.0, -0.36, 0.0), (0.44, 0.05, 1.72), "oak_solid"),
                FurnitureBoxPart((0.0, -0.86, 0.0), (0.46, 0.36, 1.76), "walnut_dark"),
                FurnitureBoxPart((0.08, 0.72, -0.40), (0.24, 0.28, 0.36), "accent_terracotta"),
                FurnitureBoxPart((0.08, 0.26, 0.32), (0.24, 0.28, 0.42), "cushion_cream"),
                FurnitureBoxPart((0.08, -0.20, -0.25), (0.24, 0.26, 0.34), "accent_sage"),
            ),
        ),
        FurnitureSpec(
            object_id="furniture_coffee_table_3",
            label="Low Oak Table",
            category="table",
            center_xyz=(-0.65, 0.23, -0.55),
            dimensions_xyz=(0.76, 0.46, 1.15),
            yaw_rad=0.0,
            material="oak_solid",
            parts=(
                FurnitureBoxPart((0.0, 0.18, 0.0), (0.76, 0.08, 1.15), "oak_solid"),
                FurnitureBoxPart((-0.30, -0.04, -0.46), (0.07, 0.38, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.30, -0.04, -0.46), (0.07, 0.38, 0.07), "walnut_dark"),
                FurnitureBoxPart((-0.30, -0.04, 0.46), (0.07, 0.38, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.30, -0.04, 0.46), (0.07, 0.38, 0.07), "walnut_dark"),
                FurnitureBoxPart((0.0, -0.10, 0.0), (0.60, 0.04, 0.94), "oak_solid"),
            ),
        ),
    ),
    wall_art=(
        WallArtSpec(wall_index=0, offset_along_wall_m=3.65, center_y_m=1.64, width_m=0.88, height_m=1.10, palette="botanical_sage"),
        WallArtSpec(wall_index=3, offset_along_wall_m=0.72, center_y_m=1.60, width_m=0.76, height_m=0.92, palette="minimal_ochre"),
    ),
    rugs=(
        RugSpec(center_xz=(-0.65, 0.35), size_xz=(2.20, 2.45), material="woven_rug_cream"),
    ),
    camera_positions=_corner_studio_cameras(),
)


ALL_ROOM_SPECS: dict[str, RoomSpec] = {
    MODERN_LIVING_ROOM.dataset_id: MODERN_LIVING_ROOM,
    L_SHAPED_KITCHEN.dataset_id: L_SHAPED_KITCHEN,
    MASTER_BEDROOM.dataset_id: MASTER_BEDROOM,
    CORNER_SUNLIT_STUDIO.dataset_id: CORNER_SUNLIT_STUDIO,
}
