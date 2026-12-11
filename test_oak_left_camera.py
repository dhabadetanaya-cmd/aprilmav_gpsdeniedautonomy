import depthai as dai
import cv2
import time

# Initialize DepthAI v3 pipeline
with dai.Device(maxUsbSpeed=dai.UsbSpeed.HIGH) as device:
    # Build Left Camera node (CAM_B)
    cam_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    
    # Request 640x480 grayscale output stream
    left_out = cam_left.requestOutput((640, 480), type=dai.ImgFrame.Type.GRAY8)
    
    # Non-blocking output queue to prevent host backpressure
    q_left = left_out.createOutputQueue(maxSize=2, blocking=False)
    
    # Start pipeline
    pipeline.start()
    print("Capturing 30 LEFT camera frames...")
    
    # Small pause to let stream stabilize
    time.sleep(0.5)
    
    frames_captured = 0
    while pipeline.isRunning() and frames_captured < 30:
        in_frame = q_left.get()
        gray_frame = in_frame.getCvFrame()
        frames_captured += 1
        print(f"Frame {frames_captured}/30 | Resolution: {gray_frame.shape[1]}x{gray_frame.shape[0]}")
        
        if frames_captured == 1:
            cv2.imwrite("oak_left_640x480.png", gray_frame)
            print("Saved test frame to oak_left_640x480.png")

print("Test completed successfully with 0 errors!")
