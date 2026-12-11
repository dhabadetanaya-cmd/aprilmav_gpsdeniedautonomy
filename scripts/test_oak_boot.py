import depthai as dai

print("Searching for OAK-D Lite...")

devices = dai.Device.getAllAvailableDevices()
print("Available devices:", devices)

if not devices:
    raise RuntimeError("No available DepthAI devices")

with dai.Device() as device:
    print("OAK booted successfully")
    print("Device ID:", device.getDeviceId())
