import cv2
import depthai as dai

SAVE_PATH = "apriltag_detection_test.png"

with dai.Device() as device:
    print("OAK-D Lite booted successfully")
    print("Live AprilTag detection started")
    print("Press q in the image window or Ctrl+C in terminal to stop")

    with dai.Pipeline(device) as pipeline:
        camera = pipeline.create(dai.node.Camera).build(
            boardSocket=dai.CameraBoardSocket.CAM_B,
            sensorFps=30,
        )

        camera_output = camera.requestOutput(
            size=(640, 480),
            type=dai.ImgFrame.Type.NV12,
            fps=30,
        )

        april_tag_node = pipeline.create(dai.node.AprilTag)
        april_tag_node.initialConfig.setFamily(
            dai.AprilTagConfig.Family.TAG_36H11
        )

        camera_output.link(april_tag_node.inputImage)

        image_queue = april_tag_node.passthroughInputImage.createOutputQueue()
        tag_queue = april_tag_node.out.createOutputQueue()

        pipeline.start()

        frame = None
        detections = None

        try:
            while pipeline.isRunning():
                img = image_queue.get()
                tags_message = tag_queue.get()

                if img is None:
                    continue

                frame = img.getCvFrame()

                if tags_message is not None:
                    detections = tags_message.aprilTags

                if detections:
                    for tag in detections:
                        top_left = (
                            int(tag.topLeft.x),
                            int(tag.topLeft.y),
                        )

                        bottom_right = (
                            int(tag.bottomRight.x),
                            int(tag.bottomRight.y),
                        )

                        center = (
                            int((top_left[0] + bottom_right[0]) / 2),
                            int((top_left[1] + bottom_right[1]) / 2),
                        )

                        cv2.rectangle(
                            frame,
                            top_left,
                            bottom_right,
                            (0, 255, 0),
                            2,
                        )

                        cv2.circle(frame, center, 4, (0, 0, 255), -1)

                        cv2.putText(
                            frame,
                            f"ID {tag.id}",
                            (top_left[0], top_left[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                        print(
                            f"AprilTag detected: ID={tag.id}, "
                            f"center=({center[0]}, {center[1]})"
                        )

                cv2.imshow("OAK LEFT - Live AprilTag Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped by user.")
                    break

        except KeyboardInterrupt:
            print("Stopped by user.")

        finally:
            pipeline.stop()

            if frame is not None:
                cv2.imwrite(SAVE_PATH, frame)
                print(f"Saved last live frame: {SAVE_PATH}")

            cv2.destroyAllWindows()
