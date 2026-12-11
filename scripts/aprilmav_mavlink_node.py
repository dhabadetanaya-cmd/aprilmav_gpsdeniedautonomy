#!/usr/bin/env python3
"""
AprilMAV MAVLink vision-position publisher.

Publishes the drone body position in the AprilTag NED frame to ArduPilot
using MAVLink VISION_POSITION_ESTIMATE.
"""

from collections import deque
import json
import math
from pathlib import Path
import time

import cv2
import depthai as dai
import numpy as np
from pymavlink import mavutil


# ---------------------------------------------------------------------------
# Paths and defaults
# ---------------------------------------------------------------------------

HOME = Path.home()

CONFIG_PATH = HOME / "aprilmav_ws" / "config" / "mavlink.json"
CAMERA_MOUNT_PATH = HOME / "aprilmav_ws" / "config" / "camera_mount.json"
CALIBRATION_PATH = HOME / "aprilmav_ws" / "oak_left_calibration.json"

DEFAULT_CONFIG = {
    "vision_connection": "udpout:127.0.0.1:14551",
    "telemetry_connection": "udpin:127.0.0.1:14552",
    "camera_fps": 10,
    "tag_id": 0,
    "tag_size_m": 0.090,
    "send_status_text": False,
}

DEFAULT_CAMERA_MOUNT = {
    "camera_forward_m": 0.09,
    "camera_left_m": 0.0,
    "camera_down_m": 0.12,
    "camera_roll_deg": 0.0,
    "camera_pitch_deg": 0.0,
    "camera_yaw_deg": 0.0,
}

MAX_REPROJECTION_ERROR_PX = 3.0
MAX_POSITION_JUMP_M = 0.20
TAG_LOSS_TIMEOUT_S = 0.5
REJECT_RESET_S = 0.5
ATTITUDE_TIMEOUT_S = 0.5
MEDIAN_WINDOW = 3
YAW_SMOOTH_WINDOW = 3

VISION_COVARIANCE = [
    0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.01, 0.0, 0.0, 0.0, 0.0,
    0.01, 0.0, 0.0, 0.0,
    0.01, 0.0, 0.0,
    0.01, 0.0,
    0.01,
]


def load_json(path: Path, default: dict) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return {**default, **data}
    except (FileNotFoundError, json.JSONDecodeError):
        return default.copy()


def load_camera_calibration(path: Path):
    with path.open("r", encoding="utf-8") as file:
        calib = json.load(file)

    intrinsics_raw = calib.get("intrinsics", calib.get("camera_matrix"))
    if intrinsics_raw is None:
        raise KeyError(f"Missing 'intrinsics' or 'camera_matrix' in {path}")
    camera_matrix = np.array(intrinsics_raw, dtype=np.float64).reshape(3, 3)

    dist_raw = calib.get("distortion_coefficients", calib.get("dist_coeffs"))
    if dist_raw is None:
        print("WARNING: No distortion coefficients found. Using zeros.")
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    else:
        dist_coeffs = np.array(dist_raw, dtype=np.float64).reshape(-1, 1)

    return camera_matrix, dist_coeffs


def rotation_matrix_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


class AprilMAVMavlinkNode:
    def __init__(self):
        self.config = load_json(CONFIG_PATH, DEFAULT_CONFIG)
        self.camera_mount = load_json(CAMERA_MOUNT_PATH, DEFAULT_CAMERA_MOUNT)
        self.camera_matrix, self.dist_coeffs = load_camera_calibration(CALIBRATION_PATH)

        half_size = float(self.config["tag_size_m"]) / 2.0
        # Tag frame: +X right, +Y top (forward/North), +Z out of tag plane (Up)
        self.object_points = np.array(
            [
                [-half_size,  half_size, 0.0],
                [ half_size,  half_size, 0.0],
                [ half_size, -half_size, 0.0],
                [-half_size, -half_size, 0.0],
            ],
            dtype=np.float64,
        )

        self.vision_connection = None
        self.telemetry_connection = None
        self.device = None
        self.pipeline = None
        self.tag_queue = None

        self.drone_roll = 0.0
        self.drone_pitch = 0.0
        self.drone_yaw = 0.0
        self.last_attitude_time = 0.0
        self.att_msg_count = 0
        self.att_rate_window_start = time.time()
        self.att_hz = 0.0

        self.pose_history = deque(maxlen=MEDIAN_WINDOW)
        self.yaw_history = deque(maxlen=YAW_SMOOTH_WINDOW)
        self.last_valid_pose = None
        self.last_detection_time = 0.0
        self.last_accept_time = 0.0
        self.last_reproj_error = 0.0
        self.stats_reject_reproj = 0

        self.last_status_time = 0.0
        self.running = True

    def reset_filters(self):
        self.pose_history.clear()
        self.yaw_history.clear()
        self.last_valid_pose = None

    def connect(self):
        vision_conn = self.config["vision_connection"]
        telem_conn = self.config["telemetry_connection"]

        print(f"Vision output connection:   {vision_conn}")
        print(f"Telemetry input connection: {telem_conn}")

        self.vision_connection = mavutil.mavlink_connection(vision_conn)
        self.telemetry_connection = mavutil.mavlink_connection(telem_conn)

        print("Waiting for CubeOrangePlus heartbeat...")
        self.telemetry_connection.wait_heartbeat()
        print("CubeOrangePlus heartbeat received.")

    def start_depthai(self):
        camera_fps = int(self.config.get("camera_fps", 10))
        self.device = dai.Device()

        calib = self.device.readCalibration()
        factory_matrix = np.array(
            calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, 640, 480),
            dtype=np.float64,
        )
        factory_dist = np.array(
            calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_B),
            dtype=np.float64,
        ).reshape(-1, 1)

        fx = float(factory_matrix[0, 0])
        print(f"Factory CAM_B fx={fx:.2f}")
        if abs(fx - 456.3) <= 15.0:
            self.camera_matrix = factory_matrix
            self.dist_coeffs = factory_dist
            print("Using factory CAM_B intrinsics and distortion coefficients.")
        else:
            print(
                f"WARNING: Factory fx={fx:.2f} differs from expected ~456.3; "
                "keeping oak_left_calibration.json."
            )

        self.pipeline = dai.Pipeline(self.device)
        mono = self.pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_B,
            sensorFps=camera_fps,
        )
        mono_out = mono.requestOutput(
            size=(640, 480),
            type=dai.ImgFrame.Type.NV12,
            fps=camera_fps,
        )

        apriltag = self.pipeline.create(dai.node.AprilTag)
        apriltag.initialConfig.setFamily(dai.AprilTagConfig.Family.TAG_36H11)
        mono_out.link(apriltag.inputImage)

        self.tag_queue = apriltag.out.createOutputQueue(maxSize=4, blocking=False)
        self.pipeline.start()
        print(f"OAK-D Lite CAM_B AprilTag pipeline started (640x480 @ {camera_fps} fps).")

    def read_mavlink_messages(self):
        while True:
            msg = self.telemetry_connection.recv_match(blocking=False)
            if msg is None:
                break

            if msg.get_type() == "ATTITUDE":
                now = time.time()
                self.drone_roll = float(msg.roll)
                self.drone_pitch = float(msg.pitch)
                self.drone_yaw = float(msg.yaw)
                self.last_attitude_time = now
                self.att_msg_count += 1
                dt = now - self.att_rate_window_start
                if dt >= 2.0:
                    self.att_hz = self.att_msg_count / dt
                    self.att_msg_count = 0
                    self.att_rate_window_start = now


    def get_latest_tag_pose(self):
        if self.tag_queue is None:
            return None

        latest_packet = None
        while self.tag_queue.has():
            latest_packet = self.tag_queue.get()

        now = time.time()
        if latest_packet is None:
            if now - self.last_detection_time > TAG_LOSS_TIMEOUT_S:
                self.reset_filters()
            return None

        target_id = int(self.config["tag_id"])
        matched_tag = None
        for tag in latest_packet.aprilTags:
            if tag.id == target_id:
                matched_tag = tag
                break

        if matched_tag is None:
            if now - self.last_detection_time > TAG_LOSS_TIMEOUT_S:
                self.reset_filters()
            return None

        image_points = np.array(
            [
                [matched_tag.topLeft.x, matched_tag.topLeft.y],
                [matched_tag.topRight.x, matched_tag.topRight.y],
                [matched_tag.bottomRight.x, matched_tag.bottomRight.y],
                [matched_tag.bottomLeft.x, matched_tag.bottomLeft.y],
            ],
            dtype=np.float64,
        )

        retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            self.object_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if retval == 0 or len(tvecs) == 0:
            if now - self.last_accept_time > REJECT_RESET_S:
                self.reset_filters()
            return None

        best_rvec = None
        best_tvec = None
        best_err = float("inf")

        for rvec_cand, tvec_cand in zip(rvecs, tvecs):
            if float(tvec_cand[2][0]) <= 0.0:
                continue
            projected, _ = cv2.projectPoints(
                self.object_points,
                rvec_cand,
                tvec_cand,
                self.camera_matrix,
                self.dist_coeffs,
            )
            err_cand = float(
                np.mean(np.linalg.norm(image_points - projected.reshape(-1, 2), axis=1))
            )
            if err_cand < best_err:
                best_err = err_cand
                best_rvec = rvec_cand
                best_tvec = tvec_cand

        if best_tvec is None:
            if now - self.last_accept_time > REJECT_RESET_S:
                self.reset_filters()
            return None

        reproj_error = best_err
        tvec = best_tvec

        side_px = float(np.mean([
            np.linalg.norm(image_points[i] - image_points[(i + 1) % 4])
            for i in range(4)
        ]))
        if reproj_error > max(MAX_REPROJECTION_ERROR_PX, 0.04 * side_px):
            self.stats_reject_reproj = getattr(self, "stats_reject_reproj", 0) + 1
            if now - self.last_accept_time > REJECT_RESET_S:
                self.reset_filters()
            return None

        raw_pos = np.array([float(tvec[0][0]), float(tvec[1][0]), float(tvec[2][0])])

        if self.last_valid_pose is not None:
            if np.linalg.norm(raw_pos - self.last_valid_pose) > MAX_POSITION_JUMP_M:
                if now - self.last_accept_time > REJECT_RESET_S:
                    self.reset_filters()
                return None

        self.pose_history.append(raw_pos)
        filtered_pos = np.median(np.array(self.pose_history), axis=0)

        dx_img = 0.5 * (
            (matched_tag.topLeft.x - matched_tag.bottomLeft.x)
            + (matched_tag.topRight.x - matched_tag.bottomRight.x)
        )
        dy_img = 0.5 * (
            (matched_tag.topLeft.y - matched_tag.bottomLeft.y)
            + (matched_tag.topRight.y - matched_tag.bottomRight.y)
        )
        raw_tag_yaw_flu = math.atan2(-dx_img, -dy_img)

        self.yaw_history.append(raw_tag_yaw_flu)
        tag_yaw_flu = math.atan2(
            sum(math.sin(a) for a in self.yaw_history),
            sum(math.cos(a) for a in self.yaw_history),
        )

        self.last_valid_pose = filtered_pos
        self.last_detection_time = now
        self.last_accept_time = now
        self.last_reproj_error = reproj_error

        return {
            "x": float(filtered_pos[0]),
            "y": float(filtered_pos[1]),
            "z": float(filtered_pos[2]),
            "tag_yaw_flu": float(tag_yaw_flu),
            "side_px": side_px,
        }

    def tag_pose_to_vision_ned(self, tag_pose):
        camera_forward = float(self.camera_mount["camera_forward_m"])
        camera_left = float(self.camera_mount["camera_left_m"])
        camera_down = float(self.camera_mount["camera_down_m"])

        camera_roll = math.radians(float(self.camera_mount["camera_roll_deg"]))
        camera_pitch = math.radians(float(self.camera_mount["camera_pitch_deg"]))
        camera_yaw = math.radians(float(self.camera_mount["camera_yaw_deg"]))

        t_tag_camera = np.array(
            [tag_pose["x"], tag_pose["y"], tag_pose["z"]],
            dtype=np.float64,
        ).reshape(3, 1)

        R_opt_to_flu = np.array(
            [
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        R_mount = rotation_matrix_from_euler(camera_roll, camera_pitch, camera_yaw)
        R_camera_to_body_flu = R_mount @ R_opt_to_flu

        camera_pos_body_flu = np.array(
            [camera_forward, camera_left, -camera_down],
            dtype=np.float64,
        ).reshape(3, 1)

        tag_pos_body_flu = R_camera_to_body_flu @ t_tag_camera + camera_pos_body_flu
        drone_pos_body_flu = -tag_pos_body_flu

        R_body_to_level = rotation_matrix_from_euler(
            self.drone_roll, -self.drone_pitch, 0.0
        )
        drone_pos_level_flu = R_body_to_level @ drone_pos_body_flu

        x_flu = float(drone_pos_level_flu[0][0])
        y_flu = float(drone_pos_level_flu[1][0])
        z_flu = float(drone_pos_level_flu[2][0])

        psi = tag_pose["tag_yaw_flu"]
        x_ned = x_flu * math.cos(psi) + y_flu * math.sin(psi)
        y_ned = x_flu * math.sin(psi) - y_flu * math.cos(psi)
        z_ned = -z_flu

        return x_ned, y_ned, z_ned

    def send_vision_position_estimate(self, x, y, z, roll, pitch, yaw):
        if self.vision_connection is None:
            return

        timestamp_us = int(time.time() * 1e6) & 0xFFFFFFFFFFFFFFFF
        self.vision_connection.mav.vision_position_estimate_send(
            timestamp_us,
            float(x),
            float(y),
            float(z),
            float(roll),
            float(pitch),
            float(yaw),
            VISION_COVARIANCE,
        )

    def send_heartbeat(self):
        if self.vision_connection is None:
            return

        self.vision_connection.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            0,
        )

    def send_status_text(self, tag_visible: bool, pose_age_s: float):
        if self.vision_connection is None:
            return

        text = (
            f"APRILMAV vis={int(tag_visible)} "
            f"age={pose_age_s:.2f}s "
            f"err={self.last_reproj_error:.1f}px"
        ).encode("utf-8")[:50]

        self.vision_connection.mav.statustext_send(
            mavutil.mavlink.MAV_SEVERITY_INFO,
            text,
        )

    def process_tag_pose(self, tag_pose):
        if tag_pose is None:
            return

        now = time.time()
        if now - self.last_attitude_time > ATTITUDE_TIMEOUT_S:
            print("WARNING: Stale ATTITUDE telemetry (>0.5s); skipping vision publish.")
            return

        x_ned, y_ned, z_ned = self.tag_pose_to_vision_ned(tag_pose)
        yaw_ned = float(tag_pose["tag_yaw_flu"])

        self.send_vision_position_estimate(
            x_ned,
            y_ned,
            z_ned,
            self.drone_roll,
            self.drone_pitch,
            yaw_ned,
        )

        print(
            f"VISION NED: X={x_ned:+.3f} m | Y={y_ned:+.3f} m | Z={z_ned:+.3f} m | "
            f"YAW={math.degrees(yaw_ned):+.1f} deg | err={self.last_reproj_error:.2f} px | "
            f"side={tag_pose['side_px']:.0f} px | att={self.att_hz:.0f} Hz"
        )

    def run(self):
        self.connect()
        self.start_depthai()

        print("AprilMAV vision publisher running. Press Ctrl+C to stop.")
        last_heartbeat_time = 0.0

        try:
            while self.running:
                self.read_mavlink_messages()
                current_time = time.time()

                if current_time - last_heartbeat_time >= 1.0:
                    last_heartbeat_time = current_time
                    self.send_heartbeat()

                tag_pose = self.get_latest_tag_pose()
                self.process_tag_pose(tag_pose)

                if (
                    bool(self.config.get("send_status_text", False))
                    and current_time - self.last_status_time >= 2.0
                ):
                    self.last_status_time = current_time
                    age = (
                        current_time - self.last_detection_time
                        if self.last_detection_time > 0.0
                        else 99.9
                    )
                    visible = age <= TAG_LOSS_TIMEOUT_S
                    self.send_status_text(visible, age)

                time.sleep(0.001)

        except KeyboardInterrupt:
            print("Stopping AprilMAV vision publisher.")

        finally:
            if self.pipeline is not None:
                self.pipeline.stop()
            if self.device is not None:
                self.device.close()
            if self.vision_connection is not None:
                self.vision_connection.close()
            if self.telemetry_connection is not None:
                self.telemetry_connection.close()


if __name__ == "__main__":
    node = AprilMAVMavlinkNode()
    node.run()
