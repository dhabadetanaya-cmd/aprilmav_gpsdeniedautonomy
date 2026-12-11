from pathlib import Path
import json
import depthai as dai

output_dir = Path.home() / "aprilmav_ws" / "calibration"
output_dir.mkdir(parents=True, exist_ok=True)

WIDTH = 640
HEIGHT = 480

with dai.Device() as device:
    calibration = device.readCalibration()

    matrix = calibration.getCameraIntrinsics(
        dai.CameraBoardSocket.CAM_B,
        WIDTH,
        HEIGHT
    )

    distortion = calibration.getDistortionCoefficients(
        dai.CameraBoardSocket.CAM_B
    )

    print("=== OAK-D Lite LEFT mono camera ===")
    print(f"Resolution: {WIDTH} x {HEIGHT}")

    print("\nCamera matrix:")
    for row in matrix:
        print(row)

    print("\nDistortion coefficients:")
    print(distortion)

    print("\nAprilMAV intrinsic values:")
    print("fx =", matrix[0][0])
    print("fy =", matrix[1][1])
    print("cx =", matrix[0][2])
    print("cy =", matrix[1][2])

    data = {
        "camera_name": "OAK-D Lite LEFT mono",
        "camera_socket": "CAM_B / LEFT",
        "width": WIDTH,
        "height": HEIGHT,
        "camera_matrix": matrix,
        "distortion_coefficients": distortion,
        "fx": matrix[0][0],
        "fy": matrix[1][1],
        "cx": matrix[0][2],
        "cy": matrix[1][2],
    }

    output_path = output_dir / "oak_d_lite_left_640x480_intrinsics.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print("\nSaved intrinsics file:")
    print(output_path)
