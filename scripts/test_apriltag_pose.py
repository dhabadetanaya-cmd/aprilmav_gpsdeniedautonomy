import json
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = ROOT / "oak_left_calibration.json"
WINDOW = "OAK LEFT - Tag 0 pose"

with CALIBRATION_PATH.open() as file:
    config = json.load(file)

K = np.asarray(config["intrinsics"], dtype=np.float64)
D = np.asarray(config["distortion_coefficients"], dtype=np.float64)
TAG_ID = int(config["tag_id"])
TAG_SIZE = float(config["tag_size_m"])

if config["resolution"] != [640, 480]:
    raise ValueError("This test requires calibration for 640 x 480")

half = TAG_SIZE / 2.0

POSE_HISTORY_SIZE = 5
MAX_POSITION_JUMP_M = 0.20
TAG_LOST_TIMEOUT_S = 0.5

pose_history = []
last_valid_pose_time = None

# Tag-local coordinates: X right, Y down, Z into the tag.
object_points = np.array(
    [
        [-half, -half, 0.0],  # top left
        [half, -half, 0.0],   # top right
        [half, half, 0.0],    # bottom right
        [-half, half, 0.0],   # bottom left
    ],
    dtype=np.float64,
)

last_print = 0.0


def rotation_matrix_to_euler_degrees(rotation_matrix):
    sy = np.sqrt(
        rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2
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
        np.degrees(roll),
        np.degrees(pitch),
        np.degrees(yaw),
    )


def camera_pose_to_drone_body(
    camera_position,
    camera_roll_deg,
    camera_pitch_deg,
    camera_yaw_deg,
):
    camera_x, camera_y, camera_z = camera_position

    camera_forward_m = 0.09
    camera_left_m = 0.00
    camera_down_m = 0.12

    drone_x = camera_y + camera_forward_m
    drone_y = camera_x + camera_left_m
    drone_z = camera_z - camera_down_m

    drone_roll_deg = camera_roll_deg
    drone_pitch_deg = -camera_pitch_deg
    drone_yaw_deg = -camera_yaw_deg

    return (
        drone_x,
        drone_y,
        drone_z,
        drone_roll_deg,
        drone_pitch_deg,
        drone_yaw_deg,
    )

with dai.Device() as device:
    with dai.Pipeline(device) as pipeline:
        camera = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_B,
            sensorFps=10,
        )

        output = camera.requestOutput(
            size=(640, 480),
            type=dai.ImgFrame.Type.NV12,
            fps=10,
        )

        detector = pipeline.create(dai.node.AprilTag)
        detector.initialConfig.setFamily(
            dai.AprilTagConfig.Family.TAG_36H11
        )

        output.link(detector.inputImage)

        image_queue = (
            detector.passthroughInputImage.createOutputQueue(
                maxSize=4,
                blocking=False,
            )
        )

        tag_queue = detector.out.createOutputQueue(
            maxSize=4,
            blocking=False,
        )

        pipeline.start()

        print("Live tag-0 pose test started.")
        print("Coordinates describe the TAG relative to the CAMERA.")
        print("X: image right | Y: image down | Z: camera forward")
        print("Press q in the window or Ctrl+C to stop.")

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

                frame = image_message.getCvFrame()

                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

                status = f"Tag {TAG_ID}: NOT VISIBLE"
                color = (0, 0, 255)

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
                        object_points,
                        image_points,
                        K,
                        D,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )

                    if not success or tvec[2, 0] <= 0:
                        status = "Pose estimation failed"
                        break

                    rotation_matrix, _ = cv2.Rodrigues(rvec)
                    roll_deg, pitch_deg, yaw_deg = (
                        rotation_matrix_to_euler_degrees(rotation_matrix)
                    )

                    current_position = tvec.reshape(3).copy()
                    now = time.monotonic()

                    if last_valid_pose_time is None:
                        accept_pose = True
                    elif (now - last_valid_pose_time) > TAG_LOST_TIMEOUT_S:
                        pose_history.clear()
                        accept_pose = True
                    else:
                        previous_position = np.median(
                            np.asarray(pose_history), axis=0
                        )
                        position_jump = np.linalg.norm(
                            current_position - previous_position
                        )
                        accept_pose = position_jump <= MAX_POSITION_JUMP_M

                    if not accept_pose:
                        status = "Pose rejected: jump or timeout"
                        break

                    pose_history.append(current_position)

                    if len(pose_history) > POSE_HISTORY_SIZE:
                        pose_history.pop(0)

                    last_valid_pose_time = now

                    filtered_position = np.median(
                        np.asarray(pose_history), axis=0
                    )

                    x, y, z = filtered_position
                    (
                        drone_x,
                        drone_y,
                        drone_z,
                        drone_roll_deg,
                        drone_pitch_deg,
                        drone_yaw_deg,
                    ) = camera_pose_to_drone_body(
                        (x, y, z),
                        roll_deg,
                        pitch_deg,
                        yaw_deg,
                    )

                    projected, _ = cv2.projectPoints(
                        object_points, rvec, tvec, K, D
                    )

                    residuals = (
                        projected.reshape(-1, 2) - image_points
                    )

                    reprojection_error = float(
                        np.sqrt(
                            np.mean(
                                np.sum(residuals ** 2, axis=1)
                            )
                        )
                    )

                    polygon = np.rint(image_points).astype(np.int32)

                    cv2.polylines(
                        frame,
                        [polygon],
                        True,
                        (0, 255, 0),
                        2,
                    )

                    cv2.drawFrameAxes(
                        frame,
                        K,
                        D,
                        rvec,
                        tvec,
                        TAG_SIZE * 0.5,
                    )

                    status = (
                        f"Tag {TAG_ID}: X={x:+.3f} "
                        f"Y={y:+.3f} Z={z:.3f} m | "
                        f"samples={len(pose_history)}"
                    )

                    color = (0, 255, 0)

                    cv2.putText(
                        frame,
                        f"Reprojection error: "
                        f"{reprojection_error:.2f} px",
                        (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                    )

                    if now - last_print >= 0.5:
                        print(
                            f"Tag {TAG_ID} in camera frame: "
                            f"X={x:+.3f} m, "
                            f"Y={y:+.3f} m, "
                            f"Z={z:.3f} m | "
                            f"roll={roll_deg:+.1f} deg, "
                            f"pitch={pitch_deg:+.1f} deg, "
                            f"yaw={yaw_deg:+.1f} deg | "
                            f"error={reprojection_error:.2f} px"
                        )
                        print(
                            f"Tag {TAG_ID} in drone-body frame: "
                            f"X={drone_x:+.3f} m, "
                            f"Y={drone_y:+.3f} m, "
                            f"Z={drone_z:.3f} m | "
                            f"roll={drone_roll_deg:+.1f} deg, "
                            f"pitch={drone_pitch_deg:+.1f} deg, "
                            f"yaw={drone_yaw_deg:+.1f} deg"
                        )

                        last_print = now

                    break

                cv2.putText(
                    frame,
                    status,
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

                cv2.imshow(WINDOW, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("\nStopped by user.")

        finally:
            pipeline.stop()
            cv2.destroyAllWindows()
