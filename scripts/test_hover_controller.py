import json
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = ROOT / "oak_left_calibration.json"
MOUNT_CONFIG_PATH = ROOT / "config" / "camera_mount.json"

TAG_ID = 0
TAG_SIZE_M = 0.090
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 10

POSE_HISTORY_SIZE = 5
MAX_POSITION_JUMP_M = 0.20
TAG_LOST_TIMEOUT_S = 0.5
PRINT_INTERVAL_S = 0.5

# Hover controller tuning (conservative bench values)
# Drone-body convention: +X forward, +Y left, +Z up, +yaw counterclockwise
KP_XY = 0.8              # (m/s) per meter of position error
KP_YAW = 0.5             # (deg/s) per degree of yaw error
DEADBAND_XY_M = 0.015    # ignore position noise smaller than 1.5 cm
DEADBAND_YAW_DEG = 2.0   # ignore yaw error smaller than 2.0 deg
MAX_VEL_XY_MPS = 0.25    # clamp horizontal velocity to +/- 0.25 m/s
MAX_YAW_RATE_DPS = 15.0  # clamp yaw rate to +/- 15.0 deg/s


with CALIBRATION_PATH.open() as file:
    calibration = json.load(file)

with MOUNT_CONFIG_PATH.open() as file:
    mount = json.load(file)

K = np.asarray(calibration["intrinsics"], dtype=np.float64)
D = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)

if calibration["resolution"] != [CAMERA_WIDTH, CAMERA_HEIGHT]:
    raise ValueError("Calibration resolution must match 640 x 480")

if calibration["tag_id"] != TAG_ID:
    raise ValueError("Calibration tag_id must match configured TAG_ID")

if not np.isclose(calibration["tag_size_m"], TAG_SIZE_M):
    raise ValueError("Calibration tag_size_m must match TAG_SIZE_M")

half_tag = TAG_SIZE_M / 2.0

tag_object_points = np.array(
    [
        [-half_tag, -half_tag, 0.0],
        [half_tag, -half_tag, 0.0],
        [half_tag, half_tag, 0.0],
        [-half_tag, half_tag, 0.0],
    ],
    dtype=np.float64,
)


def rotation_matrix_to_euler_degrees(rotation_matrix):
    sy = np.sqrt(
        rotation_matrix[0, 0] ** 2
        + rotation_matrix[1, 0] ** 2
    )

    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2],
        )
        roll = np.arctan2(
            -rotation_matrix[2, 0],
            sy,
        )
        yaw = np.arctan2(
            rotation_matrix[1, 0],
            rotation_matrix[0, 0],
        )
    else:
        pitch = np.arctan2(
            -rotation_matrix[1, 2],
            rotation_matrix[1, 1],
        )
        roll = np.arctan2(
            -rotation_matrix[2, 0],
            sy,
        )
        yaw = 0.0

    return (
        float(np.degrees(roll)),
        float(np.degrees(pitch)),
        float(np.degrees(yaw)),
    )


def camera_pose_to_drone_body(
    camera_position,
    camera_roll_deg,
    camera_pitch_deg,
    camera_yaw_deg,
):
    """Convert tag pose relative to camera into tag pose relative to drone center."""
    camera_x, camera_y, camera_z = camera_position

    drone_x = camera_y + mount["camera_forward_m"]
    drone_y = camera_x + mount["camera_left_m"]
    drone_z = camera_z + mount["camera_down_m"]

    drone_roll_deg = camera_roll_deg + mount["camera_roll_deg"]
    drone_pitch_deg = -camera_pitch_deg + mount["camera_pitch_deg"]
    drone_yaw_deg = -camera_yaw_deg + mount["camera_yaw_deg"]

    return (
        drone_x,
        drone_y,
        drone_z,
        drone_roll_deg,
        drone_pitch_deg,
        drone_yaw_deg,
    )


def apply_deadband_and_clamp(value, deadband, limit):
    if abs(value) < deadband:
        return 0.0
    return float(np.clip(value, -limit, limit))


def compute_hover_velocity_commands(drone_x, drone_y, drone_yaw_deg):
    """
    Compute drone-body velocity commands (vx, vy, yaw_rate) to center over the tag.
    - Tag in front (+drone_x) -> command +vx (forward)
    - Tag to left (+drone_y)  -> command +vy (left)
    - Tag rotated CCW (+yaw)  -> command +yaw_rate (CCW)
    """
    raw_vx = KP_XY * drone_x
    raw_vy = KP_XY * drone_y
    raw_yaw_rate = KP_YAW * drone_yaw_deg

    vx = apply_deadband_and_clamp(raw_vx, DEADBAND_XY_M * KP_XY, MAX_VEL_XY_MPS)
    vy = apply_deadband_and_clamp(raw_vy, DEADBAND_XY_M * KP_XY, MAX_VEL_XY_MPS)
    yaw_rate = apply_deadband_and_clamp(
        raw_yaw_rate,
        DEADBAND_YAW_DEG * KP_YAW,
        MAX_YAW_RATE_DPS,
    )
    return vx, vy, yaw_rate


def main():
    pose_history = []
    last_valid_pose_time = None
    last_print_time = 0.0

    latest_drone_pose = None
    latest_cmd = (0.0, 0.0, 0.0)

    with dai.Device() as device:
        with dai.Pipeline(device) as pipeline:
            camera = pipeline.create(dai.node.Camera).build(
                boardSocket=dai.CameraBoardSocket.CAM_B,
                sensorFps=CAMERA_FPS,
            )

            camera_output = camera.requestOutput(
                size=(CAMERA_WIDTH, CAMERA_HEIGHT),
                type=dai.ImgFrame.Type.NV12,
                fps=CAMERA_FPS,
            )

            april_tag_node = pipeline.create(dai.node.AprilTag)
            april_tag_node.initialConfig.setFamily(
                dai.AprilTagConfig.Family.TAG_36H11
            )

            camera_output.link(april_tag_node.inputImage)

            image_queue = (
                april_tag_node.passthroughInputImage.createOutputQueue(
                    maxSize=4,
                    blocking=False,
                )
            )

            tag_queue = april_tag_node.out.createOutputQueue(
                maxSize=4,
                blocking=False,
            )

            pipeline.start()

            print("APRILMAV standalone bench hover controller started.")
            print("NO MAVLink / ArduPilot connection active.")
            print("Convention: +vx forward, +vy left, +yaw_rate CCW.")
            print("Press Ctrl+C to stop.")

            try:
                while pipeline.isRunning():
                    now = time.monotonic()

                    # Enforce 0.5 s tag-loss timeout even when no frames have tags
                    if (
                        last_valid_pose_time is not None
                        and (now - last_valid_pose_time) > TAG_LOST_TIMEOUT_S
                    ):
                        pose_history.clear()
                        latest_drone_pose = None
                        latest_cmd = (0.0, 0.0, 0.0)

                    image_message = image_queue.get()
                    tags_message = tag_queue.get()

                    if (
                        image_message is not None
                        and tags_message is not None
                        and image_message.getSequenceNum()
                        == tags_message.getSequenceNum()
                    ):
                        for tag in tags_message.aprilTags:
                            if tag.id != TAG_ID:
                                continue

                            corners = [
                                tag.topLeft,
                                tag.topRight,
                                tag.bottomRight,
                                tag.bottomLeft,
                            ]

                            image_points = np.array(
                                [[point.x, point.y] for point in corners],
                                dtype=np.float64,
                            )

                            success, rvec, tvec = cv2.solvePnP(
                                tag_object_points,
                                image_points,
                                K,
                                D,
                                flags=cv2.SOLVEPNP_ITERATIVE,
                            )

                            if not success or tvec[2, 0] <= 0:
                                continue

                            rotation_matrix, _ = cv2.Rodrigues(rvec)
                            cam_roll, cam_pitch, cam_yaw = (
                                rotation_matrix_to_euler_degrees(rotation_matrix)
                            )

                            current_position = tvec.reshape(3).copy()

                            if (
                                last_valid_pose_time is None
                                or (now - last_valid_pose_time) > TAG_LOST_TIMEOUT_S
                                or len(pose_history) == 0
                            ):
                                pose_history.clear()
                                accept_pose = True
                            else:
                                previous_position = np.median(
                                    np.asarray(pose_history),
                                    axis=0,
                                )
                                position_jump = np.linalg.norm(
                                    current_position - previous_position
                                )
                                accept_pose = (
                                    position_jump <= MAX_POSITION_JUMP_M
                                )

                            if not accept_pose:
                                continue

                            pose_history.append(current_position)
                            if len(pose_history) > POSE_HISTORY_SIZE:
                                pose_history.pop(0)

                            last_valid_pose_time = now

                            filtered_position = np.median(
                                np.asarray(pose_history),
                                axis=0,
                            )

                            (
                                drone_x,
                                drone_y,
                                drone_z,
                                drone_roll,
                                drone_pitch,
                                drone_yaw,
                            ) = camera_pose_to_drone_body(
                                filtered_position,
                                cam_roll,
                                cam_pitch,
                                cam_yaw,
                            )

                            latest_drone_pose = (
                                drone_x,
                                drone_y,
                                drone_z,
                                drone_yaw,
                            )
                            latest_cmd = compute_hover_velocity_commands(
                                drone_x,
                                drone_y,
                                drone_yaw,
                            )
                            break

                    if (now - last_print_time) >= PRINT_INTERVAL_S:
                        if latest_drone_pose is None:
                            print(
                                "HOVER CMD | valid=false (tag lost > 0.5s) | "
                                "vx=+0.000 m/s | vy=+0.000 m/s | yaw_rate=+0.0 deg/s"
                            )
                        else:
                            dx, dy, dz, dyaw = latest_drone_pose
                            vx, vy, yaw_rate = latest_cmd
                            print(
                                f"HOVER CMD | valid=true | "
                                f"tag_pos=({dx:+.3f}, {dy:+.3f}, {dz:+.3f}) m | "
                                f"yaw={dyaw:+.1f} deg -> "
                                f"vx={vx:+.3f} m/s | vy={vy:+.3f} m/s | "
                                f"yaw_rate={yaw_rate:+.1f} deg/s"
                            )
                        last_print_time = now

            except KeyboardInterrupt:
                print("\nBench hover controller stopped.")

            finally:
                pipeline.stop()


if __name__ == "__main__":
    main()
