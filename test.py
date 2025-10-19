from ultralytics import YOLO
from PIL import Image
import cv2
import pytesseract
import matplotlib.pyplot as plt

# Set the Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR2\tesseract.exe"

# Load the trained YOLOv8 model
model = YOLO(r"C:\Users\Lenovo\Downloads\MultimediaProject\DocumentDetectionMultimedia.v7i.yolov8\runs\detect\train6\weights\best.pt")

# Perform inference on the test image
image_path = r"C:\Users\Lenovo\Downloads\MultimediaProject\DocumentDetectionMultimedia.v7i.yolov8\train3\images\pexels-karolina-grabowska-7692550_jpg.rf.50979e8cd29615dc6aa38bc69fed2534.jpg"
results = model(image_path)

# Load the image using OpenCV
image = cv2.imread(image_path)


image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


for result in results:
    boxes = result.boxes.xyxy  
    
    for box in boxes:
        x_min, y_min, x_max, y_max = map(int, box)

        
        cropped_region = image[y_min:y_max, x_min:x_max]


        gray = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY) 
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)  
        denoised = cv2.fastNlMeansDenoising(thresh, None, 30, 7, 21)  

        cropped_pil = Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))

        custom_config = r'--oem 3 --psm 6'  
        text = pytesseract.image_to_string(cropped_pil, config=custom_config)

        
        cv2.rectangle(image_rgb, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        cv2.putText(image_rgb, text.strip(), (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

      
        print(f"Extracted Text from Region ({x_min}, {y_min}, {x_max}, {y_max}):")
        print(text.strip())

plt.figure(figsize=(10, 10))
plt.imshow(image_rgb)
plt.axis('off')  # Hide axis
plt.show()
