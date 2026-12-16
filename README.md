# AprilMAV — GPS-Denied Indoor Autonomy

Autonomous indoor quadcopter localization and hover control built on **ArduCopter (CubeOrangePlus)**, an **NVIDIA Jetson**, and a downward-facing **Luxonis OAK-D Lite** camera. The companion computer detects a floor-mounted **AprilTag (`TAG_36H11`)** on the camera's left mono sensor (`CAM_B`), solves 6-DoF pose in the tag's local NED frame, compensates for camera lever arm and vehicle roll/pitch, and publishes `VISION_POSITION_ESTIMATE` over MAVLink to fuse into ArduPilot **EKF3** for indoor **`LOITER`** flight.

---

## Hardware & Wiring Stack

| Subsystem | Details |
| --- | --- |
| **Flight Controller** | CubeOrangePlus running ArduCopter, connected to Jetson via USB (`/dev/ttyACM0`) |
| **Companion Computer** | NVIDIA Jetson running DepthAI, OpenCV, `pymavlink`, and MAVProxy (`.venv` at `~/aprilmav_ws/.venv`) |
| **Vision Sensor** | Luxonis OAK-D Lite mounted downward-facing (`CAM_B` left mono, `640x480` NV12 @ `10 fps`, `fx ≈ 456.3`) |
| **Fiducial Target** | AprilTag `TAG_36H11`, `ID = 0`, `0.090 m` edge length, flat on floor (top edge aligned to local North `+X` NED / `0 deg` yaw) |
| **RC Link** | RadioMaster Boxer (internal RF `CRSF`) bound to ExpressLRS receiver wired to `TELEM2` (`SERIAL2`, `SERIAL2_PROTOCOL = 23`) |

---

## Software Architecture & Pose Pipeline

The main runtime node is [`scripts/aprilmav_mavlink_node.py`](scripts/aprilmav_mavlink_node.py):

1. **Calibration Loading:** Reads factory `CAM_B` intrinsics and distortion coefficients via `device.readCalibration()`, falling back to [`oak_left_calibration.json`](oak_left_calibration.json) if factory `fx` deviates from `~456.3`.
2. **On-Device AprilTag Detection:** Runs DepthAI's `AprilTag` node (`TAG_36H11`) on `CAM_B` (`640x480` NV12).
3. **PnP Pose Estimation:** Solves corner coordinates with `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)` in a right-handed tag frame (`+X` right, `+Y` top/North, `+Z` up) and selects the `Z > 0` branch with lowest reprojection error.
4. **Outlier Gating & Filtering:**
   - Tag-size-scaled reprojection gate: `reproj_error <= max(3.0, 0.04 * side_px)`
   - Position jump rejection (`MAX_POSITION_JUMP_M = 0.20 m`)
   - 3-sample median position filter (`MEDIAN_WINDOW = 3`) and circular yaw smoothing (`YAW_SMOOTH_WINDOW = 3`)
   - Automatic filter reset on `0.5 s` tag loss or sustained rejection (`TAG_LOSS_TIMEOUT_S = 0.5`, `REJECT_RESET_S = 0.5`)
   - `ATTITUDE` staleness guard (`ATTITUDE_TIMEOUT_S = 0.5 s`)
5. **Lever Arm, Attitude & Frame Transform:** Converts optical coordinates to body FLU, applies the camera mount offset/rotation from [`config/camera_mount.json`](config/camera_mount.json), levels using ArduPilot `ATTITUDE` roll/pitch, rotates into world NED using tag yaw, and sends `VISION_POSITION_ESTIMATE` at camera frame rate (`~10 Hz`).

---

## Repository Structure

```text
aprilmav_ws/
├── config/
│   ├── camera_mount.json          # Camera-to-CG lever arm & orientation offsets
│   └── mavlink.json               # MAVLink UDP endpoints, tag ID, and tag size
├── calibration/
│   ├── 194430103111087E00_effective_calibration.json
│   ├── 194430103111087E00_factory_calibration.json
│   └── oak_d_lite_left_640x480_intrinsics.json
├── documentation/
│   └── aprilmav_git_revision.txt  # Upstream stephendade/aprilmav reference commit
├── scripts/
│   ├── aprilmav_mavlink_node.py   # Main DepthAI -> MAVLink VISION_POSITION_ESTIMATE node
│   ├── aprilmav_pose_node.py      # Standalone AprilTag pose & CSV logger
│   ├── check_vision_messages.py   # MAVLink connection/message check helper
│   ├── dump_oak_calibration.py    # Export OAK-D Lite EEPROM calibration JSONs
│   ├── oak_device_info.py         # Print OAK-D Lite device ID and board revision
│   ├── print_oak_left_intrinsics.py # Print/save CAM_B 640x480 intrinsics
│   ├── test_apriltag_detection.py # Live AprilTag detection test
│   ├── test_apriltag_pipeline_only.py # DepthAI AprilTag pipeline smoke test
│   ├── test_apriltag_pose.py      # Interactive tag pose visualization test
│   ├── test_hover_controller.py   # Pose/hover controller prototype script
│   ├── test_oak_boot.py           # OAK-D Lite USB enumeration & boot check
│   └── test_oak_left_camera.py    # CAM_B 640x480 capture test
├── IMP.txt                        # Quick terminal launch commands
├── mav.parm                       # ArduCopter parameter snapshot from CubeOrangePlus
└── oak_left_calibration.json      # Fallback CAM_B intrinsics & distortion coefficients
```

*(Virtual environments `.venv/`, flight/pose logs `logs/`, telemetry logs `*.tlog`, and the upstream reference clone `src/aprilmav/` are excluded via `.gitignore`.)*

---

## Configuration

### [`config/mavlink.json`](config/mavlink.json)
Defines MAVLink UDP connections and target AprilTag properties:
- `vision_connection`: `"udpout:127.0.0.1:14551"` (sends `VISION_POSITION_ESTIMATE` to MAVProxy)
- `telemetry_connection`: `"udpin:127.0.0.1:14552"` (receives `ATTITUDE` from MAVProxy)
- `tag_id`: `0`
- `tag_size_m`: `0.090`

### [`config/camera_mount.json`](config/camera_mount.json)
Defines the physical offset of `CAM_B` relative to the drone CG (`camera_forward_m`, `camera_left_m`, `camera_down_m`, and mount Euler angles in degrees). Because the lever arm is compensated in `aprilmav_mavlink_node.py`, ArduPilot's `VISO_POS_X/Y/Z` remain `0`.

### ArduPilot Parameters ([`mav.parm`](mav.parm))
Key vision and indoor navigation settings:
- `VISO_TYPE = 1` (MAVLink `VISION_POSITION_ESTIMATE`)
- `VISO_POS_X = 0`, `VISO_POS_Y = 0`, `VISO_POS_Z = 0`
- `EK3_SRC1_POSXY = 6` (`ExternalNav`), `EK3_SRC1_POSZ = 2` (`Rangefinder(1D Lidar)`), `EK3_SRC1_YAW = 6` (`ExternalNav`)
- `GPS1_TYPE = 0`, `FENCE_ENABLE = 0`, `FS_EKF_ACTION = 2` (fallback to `AltHold`)
- `SERIAL2_PROTOCOL = 23` (`RCIN` for CRSF/ELRS), `SERIAL4_PROTOCOL = -1`, `RSSI_TYPE = 3`

---

## Running the Node

### 1. Start MAVProxy (Terminal 1)
Connect MAVProxy to the CubeOrangePlus, accept vision input on `14551`, forward telemetry (`ATTITUDE`) to `14552`, and optionally stream to a ground station (adapt IP/baud as needed from [`IMP.txt`](IMP.txt)):

```bash
mavproxy.py --master=/dev/ttyACM0 --baudrate=921600 \
  --master=udpin:127.0.0.1:14551 \
  --out=udp:127.0.0.1:14552 \
  --out=udp:<GCS_IP>:14550 \
  --cmd="module unload map; module unload console; set streamrate 20"
```

### 2. Start the Vision Publisher (Terminal 2)

```bash
cd ~/aprilmav_ws
source .venv/bin/activate
python scripts/aprilmav_mavlink_node.py
```

On the bench with the tag visible, verify `VISION NED` coordinates, `att >= 20 Hz`, and `EKF3 IMU0/IMU1/IMU2 is using external nav data` in your GCS.

---

## Current Status
- **Bench Verification:** `VISION_POSITION_ESTIMATE` NED coordinates and EKF3 external navigation fusion verified on the bench.
- **Active Flight Testing:** Tuning pre-flight level/RC trims, takeoff procedure (`ALT_HOLD` -> `LOITER`), and tag FOV coverage for reliable indoor hover capture.
Flight text videos:-
https://github.com/user-attachments/assets/2b9ce537-029f-4918-acca-2895c7205d9a
https://github.com/user-attachments/assets/cbafb4a6-6a1f-4125-82a7-09f18e326a1c
https://github.com/user-attachments/assets/3d480f30-4920-484d-8d97-101b54c81ba1


