"""Fixed camera geometry in the directional model's ENU/left-bank convention.

No occlusion, terrain model, gimbal or target motion is assumed. Camera target
offset is ENU relative to the active route goal, for a reproducible static test.
"""
from dataclasses import dataclass
from math import isfinite, radians
import casadi as ca
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    coverage_pattern: str = "directional"
    weight: float = 10000.0
    offset_forward_m: float = 0.01
    azimuth_deg: float = 0.0  # nose mount, body FLU forward
    elevation_deg: float = -30.0
    horizontal_fov_deg: float = 60.0
    vertical_fov_deg: float = 60.0
    minimum_range_m: float = 0.0
    maximum_range_m: float = 100.0
    target_offset_east_m: float = 0.0
    target_offset_north_m: float = -275.0
    target_offset_up_m: float = -60.0

    def __post_init__(self):
        if not all(isfinite(v) for k, v in vars(self).items() if k != "coverage_pattern"):
            raise ValueError("camera settings must be finite")
        if self.weight <= 0 or not 0 <= self.minimum_range_m < self.maximum_range_m:
            raise ValueError("camera weight/range bounds are invalid")
        if self.coverage_pattern not in ("directional", "azimuth_omni"):
            raise ValueError("unsupported payload coverage pattern")
        if not 0 < self.vertical_fov_deg < 180:
            raise ValueError("payload vertical full FOV must be in (0, 180) degrees")
        if self.coverage_pattern == "azimuth_omni":
            if self.horizontal_fov_deg != 360 or self.elevation_deg != 0:
                raise ValueError("azimuth_omni requires 360 horizontal FOV and zero mount elevation")
        elif not 0 < self.horizontal_fov_deg < 180:
            raise ValueError("directional horizontal full FOV must be in (0, 180) degrees")
        if not -90 <= self.elevation_deg <= 90:
            raise ValueError("camera elevation must be in [-90, 90] degrees")

    @property
    def offset(self):
        return ca.DM([self.target_offset_east_m, self.target_offset_north_m, self.target_offset_up_m])


def geometry(state, target, config):
    """Return rectangular-frustum margins and smooth visibility [0,1]."""
    phi, theta, psi = -state[3], -state[4], state[5]  # model -> FLU Euler
    cx, sx, cy, sy, cz, sz = ca.cos(phi), ca.sin(phi), ca.cos(theta), ca.sin(theta), ca.cos(psi), ca.sin(psi)
    rx = ca.vertcat(ca.horzcat(1, 0, 0), ca.horzcat(0, cx, -sx), ca.horzcat(0, sx, cx))
    ry = ca.vertcat(ca.horzcat(cy, 0, sy), ca.horzcat(0, 1, 0), ca.horzcat(-sy, 0, cy))
    rz = ca.vertcat(ca.horzcat(cz, -sz, 0), ca.horzcat(sz, cz, 0), ca.horzcat(0, 0, 1))
    body_vector = (rz @ ry @ rx).T @ (target - state[:3]) - ca.DM([config.offset_forward_m, 0, 0])
    az, el = radians(config.azimuth_deg), radians(config.elevation_deg)
    forward = ca.DM([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    horizontal = ca.DM([-np.sin(az), np.cos(az), 0])
    vertical = ca.DM([-np.sin(el)*np.cos(az), -np.sin(el)*np.sin(az), np.cos(el)])
    depth, h, v = (ca.dot(axis, body_vector) for axis in (forward, horizontal, vertical))
    distance = ca.sqrt(ca.dot(body_vector, body_vector) + 1e-8)
    if config.coverage_pattern == "azimuth_omni":
        # Ring about body vertical: no preferred azimuth, ±vertical_FOV/2.
        # Smooth radial norm remains finite on its axis. The hard evaluator
        # removes this epsilon so it cannot enlarge the measured coverage.
        depth = ca.sqrt(depth**2 + h**2 + 1e-8)
        h = 0
        h_limit = distance
    else:
        h_limit = depth * np.tan(radians(config.horizontal_fov_deg)/2)
    v_limit = depth * np.tan(radians(config.vertical_fov_deg)/2)
    margins = ca.vertcat(depth, h_limit-h, h_limit+h, v_limit-v, v_limit+v,
                        distance-config.minimum_range_m, config.maximum_range_m-distance)
    # Dimensionless smooth inequalities. Avoid division by forward depth, which
    # is singular at the camera plane and incorrectly accepts targets behind it.
    scales = ca.vertcat(distance, distance, distance, distance, distance,
                        config.maximum_range_m, config.maximum_range_m)
    factors = 0.5*(1 + ca.tanh(10*margins/scales))
    reward = 1
    for i in range(7):
        reward *= factors[i]
    return margins, reward, distance


def finite_cylinder_distance_squared(position, top, radius, height):
    """Squared distance to a solid pole; top is ENU and the base is top.z-height.

    Squared positive parts keep cap/side joins continuously differentiable.
    The radial epsilon is subtracted so it cannot overestimate safe clearance.
    """
    delta = position - top
    radial = ca.sqrt(ca.sumsqr(delta[:2]) + 1e-12) - 1e-6
    side_gap = ca.fmax(radial - radius, 0)
    cap_gap = ca.fmax(ca.fmax(delta[2], -height-delta[2]), 0)
    return side_gap**2 + cap_gap**2


class CameraEvaluator:
    def __init__(self, config):
        self.config = config
        x, target = ca.MX.sym("x", 7), ca.MX.sym("target", 3)
        self.function = ca.Function("camera", [x, target], list(geometry(x, target, config)))

    def evaluate(self, state, target, target_radius_m=2.0, aircraft_radius_m=3.0,
                 exclusion_geometry="sphere", target_height_m=60.0):
        if exclusion_geometry not in ("sphere", "vertical_cylinder", "finite_cylinder"):
            raise ValueError("unsupported target exclusion geometry")
        if not np.isfinite(state).all() or not np.isfinite(target).all():
            raise ValueError("camera evaluation requires finite inputs")
        if not all(isfinite(v) and v > 0 for v in
                   (target_radius_m, aircraft_radius_m, target_height_m)):
            raise ValueError("target dimensions and aircraft radius must be finite and positive")
        margins, reward, distance = self.function(state, target)
        margins = np.asarray(margins).reshape(-1)
        depth = margins[0]
        horizontal = (margins[2]-margins[1])/2
        vertical = (margins[4]-margins[3])/2
        # The symbolic reward keeps its smooth sqrt(r^2+epsilon). Hard
        # visibility metrics use physical camera-to-target distance so epsilon
        # cannot push an exact maximum-range target outside the range gate.
        pitch, yaw = state[4], state[5]
        nose_direction = np.array([np.cos(pitch)*np.cos(yaw),
                                   np.cos(pitch)*np.sin(yaw), np.sin(pitch)])
        camera_delta = (np.asarray(target)-np.asarray(state[:3])
                        - self.config.offset_forward_m*nose_direction)
        r = float(np.linalg.norm(camera_delta))
        margins[5] = r-self.config.minimum_range_m
        margins[6] = self.config.maximum_range_m-r
        if self.config.coverage_pattern == "azimuth_omni":
            depth = float(np.sqrt(max(float(depth)**2 - 1e-8, 0.)))
            limit = depth * np.tan(radians(self.config.vertical_fov_deg)/2)
            margins[:5] = [depth, r, r, limit-vertical, limit+vertical]
        plane_distances = margins.copy()
        if self.config.coverage_pattern == "directional":
            plane_distances[1:3] *= np.cos(radians(self.config.horizontal_fov_deg)/2)
        plane_distances[3:5] *= np.cos(radians(self.config.vertical_fov_deg)/2)
        center_distance = float(np.linalg.norm(np.asarray(target)-np.asarray(state[:3])))
        lateral_distance = float(np.linalg.norm(np.asarray(target[:2])-np.asarray(state[:2])))
        clearance_distance = lateral_distance if exclusion_geometry == "vertical_cylinder" else center_distance
        surface_clearance = clearance_distance-target_radius_m-aircraft_radius_m
        if exclusion_geometry == "finite_cylinder":
            side_gap = max(lateral_distance-target_radius_m, 0.)
            cap_gap = max(state[2]-target[2], target[2]-target_height_m-state[2], 0.)
            surface_clearance = float(np.hypot(side_gap, cap_gap))-aircraft_radius_m
        return {"in_view": bool(margins.min() >= 0),
                "in_range": bool(self.config.minimum_range_m <= r <= self.config.maximum_range_m),
                "full_target_in_view": bool(plane_distances.min() >= target_radius_m),
                "smooth_visibility": float(reward), "range_m": r,
                "center_distance_m": center_distance,
                "surface_clearance_m": surface_clearance,
                "lateral_center_distance_m": lateral_distance,
                "lateral_surface_clearance_m": lateral_distance-target_radius_m-aircraft_radius_m,
                "boresight_error_deg": float(np.degrees(np.arctan2(np.hypot(horizontal,vertical),depth))),
                "horizontal_error_deg": float(np.degrees(np.arctan2(horizontal,depth))),
                "vertical_error_deg": float(np.degrees(np.arctan2(vertical,depth))),
                **{f"frustum_margin_{i}_m": float(value) for i,value in enumerate(margins)}}


@dataclass(frozen=True)
class TargetExclusionConfig:
    """Provisional airframe radius; finite pole extends down from the target top."""
    geometry: str = "sphere"
    target_radius_m: float = 2.0
    aircraft_radius_m: float = 3.0
    clearance_margin_m: float = 5.0
    target_offset_east_m: float = 0.0
    target_offset_north_m: float = -275.0
    target_offset_up_m: float = -60.0
    target_height_m: float = 60.0

    def __post_init__(self):
        if self.geometry not in ("sphere", "vertical_cylinder", "finite_cylinder"):
            raise ValueError("target exclusion geometry must be sphere, vertical_cylinder or finite_cylinder")
        if not all(isfinite(v) for k, v in vars(self).items() if k != "geometry"):
            raise ValueError("target exclusion settings must be finite")
        if min(self.target_radius_m, self.aircraft_radius_m, self.target_height_m) <= 0 or self.clearance_margin_m < 0:
            raise ValueError("target dimensions and aircraft radius must be positive; margin nonnegative")

    @property
    def offset(self):
        return [self.target_offset_east_m, self.target_offset_north_m, self.target_offset_up_m]

    @property
    def exclusion_radius_m(self):
        return self.target_radius_m + self.aircraft_radius_m + self.clearance_margin_m
