from pathlib import Path
import depthai as dai

output_dir = Path.home() / "aprilmav_ws" / "calibration"
output_dir.mkdir(parents=True, exist_ok=True)

with dai.Device() as device:
    device_id = device.getDeviceId()
    calibration = device.readCalibration()

    effective_path = output_dir / f"{device_id}_effective_calibration.json"
    calibration.eepromToJsonFile(str(effective_path))

    print("Saved effective calibration:")
    print(effective_path)

    try:
        factory_calibration = device.readFactoryCalibration()
        factory_path = output_dir / f"{device_id}_factory_calibration.json"

        factory_calibration.eepromToJsonFile(str(factory_path))

        print("Saved factory calibration:")
        print(factory_path)

    except Exception as error:
        print("Factory calibration could not be dumped separately.")
        print("Effective calibration was saved and is suitable for use.")
        print("Reason:", error)
