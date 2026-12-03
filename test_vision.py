import cv2
import torch
import threading
import time
from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image

# Global variables to share data safely between threads
latest_frame = None
box_results = None
running = True

print("Loading local Hugging Face model and processor...")
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

# Thread A: Dedicated to constantly pulling frames from the USB webcam at maximum speed
def camera_stream_thread():
    global latest_frame, running
    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cam.isOpened():
        print("Error: Could not open the USB webcam.")
        running = False
        return

    while running:
        ret, frame = cam.read()
        if ret:
            latest_frame = frame
        time.sleep(0.01) # Small rest to prevent core thrashing
        
    cam.release()

# Thread B: Dedicated to processing frames with the AI model asynchronously
def ai_processing_thread():
    global latest_frame, box_results, running
    
    while running:
        if latest_frame is not None:
            # Copy current frame locally so Thread A can keep updating the global one
            local_frame = latest_frame.copy()
            
            # Optimization: Downscale image resolution slightly for faster AI math execution
            ai_ready_frame = cv2.resize(local_frame, (320, 240))
            color_corrected = cv2.cvtColor(ai_ready_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(color_corrected)
            
            # Prepare image inputs
            inputs = processor(images=pil_image, return_tensors="pt")
            
            # Run inference
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Scale boxes to fit the actual 640x480 resolution layout we display
            target_sizes = torch.tensor([[480, 640]])
            results = processor.post_process_object_detection(outputs, threshold=0.7, target_sizes=target_sizes)
            
            # Share results back to main loop
            box_results = results[0]
            
        time.sleep(0.05) # Give the Pi CPU a breath between AI loops

# Launch both background threads
t1 = threading.Thread(target=camera_stream_thread)
t2 = threading.Thread(target=ai_processing_thread)
t1.start()
t2.start()

print("\n=== Optimized Low-Latency Tracking Started ===")
print(" -> Press 'q' on your keyboard inside the video window to quit.")

# Main Thread: Handles drawing boxes and rendering the window smoothly
while running:
    if latest_frame is None:
        continue
        
    display_frame = latest_frame.copy()
    
    # Draw the most recently computed bounding boxes if available
    if box_results is not None:
        for score, label, box in zip(box_results["scores"], box_results["labels"], box_results["boxes"]):
            x1, y1, x2, y2 = [int(i) for i in box.tolist()]
            object_name = model.config.id2label[label.item()]
            confidence = round(score.item() * 100, 1)
            
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_frame, f"{object_name} {confidence}%", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        
    # Render frame instantly to screen
    cv2.imshow("Raspberry Pi 5 - Threaded AI Object Tracker", display_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

# Clean up window frames
cv2.destroyAllWindows()
print("Pipeline safely closed.")

