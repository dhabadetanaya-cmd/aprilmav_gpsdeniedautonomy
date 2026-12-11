from pymavlink import mavutil
import json
from pathlib import Path

config = json.loads(
    (Path(__file__).resolve().parents[1] / "config" / "mavlink.json").read_text()
)

master = mavutil.mavlink_connection(
    config["connection"],
    baud=config["baudrate"],
)

master.wait_heartbeat()
print("Heartbeat received. Listening for VISION_POSITION_ESTIMATE...")

count = 0

while True:
    message = master.recv_match(
        type="VISION_POSITION_ESTIMATE",
        blocking=True,
        timeout=5,
    )

    if message is None:
        print("No VISION_POSITION_ESTIMATE received in 5 seconds.")
        continue

    count += 1

    print(
        f"Received #{count}: "
        f"X={message.x:+.3f} m, "
        f"Y={message.y:+.3f} m, "
        f"Z={message.z:+.3f} m, "
        f"roll={message.roll:+.3f} rad, "
        f"pitch={message.pitch:+.3f} rad, "
        f"yaw={message.yaw:+.3f} rad"
    )
