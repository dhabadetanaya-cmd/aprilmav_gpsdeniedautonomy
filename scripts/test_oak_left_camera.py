import cv2
import depthai as dai

SAVE_PATH = "oak_left_640x480.png"
FRAME_COUNT = 30

with dai.Device() as device:
    print("OAK-D Lite booted successfully")

    with dai.Pipeline(device) as pipeline:
        camera = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_B,
            sensorFps=30,
        )

        output = camera.requestOutput(
            size=(640, 480),
            type=dai.ImgFrame.Type.NV12,
            fps=30,
        )

        queue = output.createOutputQueue()

        pipeline.start()
        print("Capturing", FRAME_COUNT, "LEFT camera frames...")

        frame = None
        frames_received = 0

        while pipeline.isRunning() and frames_received < FRAME_COUNT:
            img = queue.get()

            if img is None:
                continue

            frame = img.getCvFrame()
            frames_received += 1

            if frames_received == 1:
                print("First frame received")
                print("Frame shape:", frame.shape)

        pipeline.stop()

        if frame is None:
            raise RuntimeError("No frames received from LEFT camera")

        cv2.imwrite(SAVE_PATH, frame)

        print("Saved:", SAVE_PATH)
        print("Image size:", frame.shape)
