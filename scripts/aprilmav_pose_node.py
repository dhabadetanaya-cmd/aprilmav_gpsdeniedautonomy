import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = ROOT / "oak_left_calibration.json"
MOUNT_CONFIG_PATH = ROOT / "config" / "camera_mount.json"
LOG_DIR = ROOT / "logs"

TAG_ID = 0
TAG_SIZE_M = 0.090
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 10

POSE_HISTORY_SIZE = 5
MAX_POSITION_JUMP_M = 0.20
PRINT_INTERVAL_S = 0.5


with CALIBRATION_PATH.open() as file:
    calibration = json.load(file)

with MOUNT_CONFIG_PATH.open() as file:
    mount = json.load(file)

K = np.asarray(calibration["intrinsics"], dtype=np.float64)
D = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)

if calibration["resolution"] != [CAMERA_WIDTH, CAMERA_HEIGHT]:
    raise ValueError(
        "Calibration resolution must match the camera output resolution"
    )

if calibration["tag_id"] != TAG_ID:
    raise ValueError(
        "Calibration tag_id must match the configured AprilTag ID"
    )

if not np.isclose(calibration["tag_size_m"], TAG_SIZE_M):
    raise ValueError(
        "Calibration tag_size_m must match the configured tag size"
    )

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

pose_history = []
last_valid_pose_time = None
last_print_time = 0.0

LOG_DIR.mkdir(exist_ok=True)

log_path = LOG_DIR / (
    "aprilmav_pose_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".csv"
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
    camera_x, camera_y, camera_z = camera_position

    drone_x = -camera_y + mount["camera_forward_m"]
    drone_y = -camera_x + mount["camera_left_m"]
    drone_z = camera_z - mount["camera_down_m"]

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


def print_pose(
    drone_x,
    drone_y,
    drone_z,
    drone_roll_deg,
    drone_pitch_deg,
    drone_yaw_deg,
    reprojection_error,
):
    print(
        "APRILMAV POSE | "
        f"X={drone_x:+.3f} m | "
        f"Y={drone_y:+.3f} m | "
        f"Z={drone_z:+.3f} m | "
        f"roll={drone_roll_deg:+.1f} deg | "
        f"pitch={drone_pitch_deg:+.1f} deg | "
        f"yaw={drone_yaw_deg:+.1f} deg | "
        f"error={reprojection_error:.2f} px | "
        "valid=true"
    )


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

        csv_file = log_path.open("w", newline="")
        csv_writer = csv.writer(csv_file)

        csv_writer.writerow(
            [
                "timestamp_s",
                "drone_x_m",
                "drone_y_m",
                "drone_z_m",
                "roll_deg",
                "pitch_deg",
                "yaw_deg",
                "reprojection_error_px",
            ]
        )
        csv_file.flush()

        print("APRILMAV pose output module started.")
        print(f"CSV log: {log_path}")
        print("Drone-body convention: X forward, Y left, Z up.")
        print("Press Ctrl+C to stop.")

        try:
            while pipeline.isRunning():
                image_message = image_queue.get()
                tags_message = tag_queue.get()

                if image_message is None or tags_message is None:
                    continue

                if (
                    image_message.getSequenceNum()
                    != tags_message.getSequenceNum()
                ):
                    continue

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
                    camera_roll, camera_pitch, camera_yaw = (
                        rotation_matrix_to_euler_degrees(
                            rotation_matrix
                        )
                    )

                    current_position = tvec.reshape(3).copy()
                    current_time = time.monotonic()

                    if last_valid_pose_time is None:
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

                    last_valid_pose_time = current_time

                    filtered_position = np.median(
                        np.asarray(pose_history),
                        axis=0,
                    )

                    projected, _ = cv2.projectPoints(
                        tag_object_points,
                        rvec,
                        tvec,
                        K,
                        D,
                    )

                    residuals = (
                        projected.reshape(-1, 2)
                        - image_points
                    )

                    reprojection_error = float(
                        np.sqrt(
                            np.mean(
                                np.sum(residuals ** 2, axis=1)
                            )
                        )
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
                        camera_roll,
                        camera_pitch,
                        camera_yaw,
                    )

                    csv_writer.writerow(
                        [
                            time.time(),
                            drone_x,
                            drone_y,
                            drone_z,
                            drone_roll,
                            drone_pitch,
                            drone_yaw,
                            reprojection_error,
                        ]
                    )
                    csv_file.flush()

                    if (
                        current_time - last_print_time
                        >= PRINT_INTERVAL_S
                    ):
                        print_pose(
                            drone_x,
                            drone_y,
                            drone_z,
                            drone_roll,
                            drone_pitch,
                            drone_yaw,
                            reprojection_error,
                        )
                        last_print_time = current_time

                    break

        except KeyboardInterrupt:
            print("\nAPRILMAV pose output module stopped.")

        finally:
            pipeline.stop()
            csv_file.close()
