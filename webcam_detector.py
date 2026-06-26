"""
Real-time object detection using YOLOv8 and OpenCV.
Press 'q' to exit the webcam window.
"""

import cv2
from ultralytics import YOLO
import torch

def main():
    # Check if CUDA (GPU) is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the pre-trained YOLOv8n model (nano version - fast and lightweight)
    # You can change to 'yolov8s.pt' or 'yolov8m.pt' for better accuracy (slower)
    model = YOLO("yolov8n.pt")
    model.to(device)

    # Open webcam (0 is the default camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Set resolution (optional, adjust to your camera's capabilities)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Press 'q' to quit.")

    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Run YOLOv8 inference on the frame
        # 'stream=True' returns a generator for real-time processing
        results = model(frame, stream=True, device=device)

        # Iterate over results (only one frame in stream)
        for result in results:
            # Plot bounding boxes, labels, and confidence scores
            annotated_frame = result.plot()

            # Display the frame
            cv2.imshow("Real-time Object Detection", annotated_frame)

        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")

if __name__ == "__main__":
    main()
