import cv2
from ultralytics import YOLO
import easyocr

# Load YOLOv8 model (pretrained or your custom trained model for license plates)
model = YOLO(r"C:\Users\C15tqk\PycharmProjects\CarPark\runs\detect\train2\weights\best.pt")   # replace with your trained weights

# Initialize EasyOCR reader (Vietnamese + English if needed)
reader = easyocr.Reader(['en','vi'])

# Open webcam (0) or use video file
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection
    results = model(frame)

    # Process results
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()  # bounding boxes (x1, y1, x2, y2)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            # Crop license plate region
            lp_crop = frame[y1:y2, x1:x2]

            # Run OCR on cropped plate
            if lp_crop.size > 0:
                ocr_result = reader.readtext(lp_crop)
                text = " ".join([res[1] for res in ocr_result])  # concatenate OCR results

                # Draw results on frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("License Plate Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
