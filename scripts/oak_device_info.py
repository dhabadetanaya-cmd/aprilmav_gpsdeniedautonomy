import depthai as dai

with dai.Device() as device:
    print("OAK device detected")
    print("Device ID:", device.getDeviceId())

    calibration = device.readCalibration()
    eeprom = calibration.getEepromData()

    print("Board name:", eeprom.boardName)
    print("Board revision:", eeprom.boardRev)

    print("\nConnected camera features:")

    for camera in device.getConnectedCameraFeatures():
        print(camera)

