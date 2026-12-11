import depthai as dai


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

        print("AprilTag pipeline-only test started.")
        print("Press Ctrl+C to stop.")

        frame_count = 0
        tag_count = 0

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

                frame_count += 1
                tag_count += len(tags_message.aprilTags)

                if frame_count % 10 == 0:
                    print(
                        f"Frames: {frame_count} | "
                        f"Tags seen total: {tag_count}"
                    )

        except KeyboardInterrupt:
            print("\nStopped by user.")

        finally:
            pipeline.stop()
