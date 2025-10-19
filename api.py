from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import cv2
import pytesseract
from ultralytics import YOLO
import numpy as np

# Initialize FastAPI app
app = FastAPI()

# Load the trained YOLOv8 model
model = YOLO(r"C:\Users\Lenovo\Downloads\MultimediaProject\DocumentDetectionMultimedia.v7i.yolov8\runs\detect\train6\weights\best.pt")


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR2\tesseract.exe"
from fastapi.middleware.cors import CORSMiddleware


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload/")
async def upload_image(file: UploadFile = File(...)):
    """Handle file uploads."""
    try:
        # Read image from the uploaded file
        image = Image.open(file.file).convert("RGB")
        return JSONResponse(content={"message": "Image uploaded successfully!", "size": image.size})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})
@app.post("/detect/")
async def detect_objects(file: UploadFile = File(...)):
    """Detect objects and extract text in the uploaded image using YOLOv8 and OCR."""
    try:
        # Load the image
        img = Image.open(file.file).convert("RGB")
        img_array = np.array(img)

        # Run YOLOv8 detection
        results = model(img_array)
        detections = []
        texts = []
        
        # Convert image to RGB for drawing bounding boxes
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        for box in results[0].boxes.xyxy:  # Loop through detections
            x_min, y_min, x_max, y_max = map(int, box[:4])
            detections.append({"box": [x_min, y_min, x_max, y_max]})

            # Crop the detected region
            cropped_region = img_array[y_min:y_max, x_min:x_max]

            # Preprocess (grayscale, thresholding, denoising)
            gray = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)  # Apply thresholding
            denoised = cv2.fastNlMeansDenoising(thresh, None, 30, 7, 21)  # Denoise the image

            # Convert the preprocessed image to PIL format for Tesseract
            cropped_pil = Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))

            # Perform OCR on the cropped region
            custom_config = r'--oem 3 --psm 6'  # You can try other psm values like --psm 3, --psm 7
            text = pytesseract.image_to_string(cropped_pil, config=custom_config)

            # Draw the bounding box on the image
            cv2.rectangle(img_rgb, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Overlay the text on the image (adjust position if necessary)
            cv2.putText(img_rgb, text.strip(), (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Append the extracted text and region coordinates
            texts.append({"region": [x_min, y_min, x_max, y_max], "text": text.strip()})

            # Print the extracted text for each region
            print(f"Extracted Text from Region ({x_min}, {y_min}, {x_max}, {y_max}):")
            print(text.strip())

        return JSONResponse(content={"detections": detections, "extracted_texts": texts})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})

@app.post("/extract-text/")
async def extract_text(file: UploadFile = File(...)):
    """Extract text from detected regions using OCR."""
    try:
        # Load the image
        img = Image.open(file.file).convert("RGB")
        img_array = np.array(img)

        # Run YOLOv8 detection
        results = model(img_array)
        texts = []
        
        # Convert image to RGB for drawing bounding boxes
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        for box in results[0].boxes.xyxy:  # Loop through detections
            x_min, y_min, x_max, y_max = map(int, box[:4])

            # Crop the detected region
            cropped_region = img_array[y_min:y_max, x_min:x_max]

            # Preprocess (grayscale, thresholding, denoising)
            gray = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)  # Apply thresholding
            denoised = cv2.fastNlMeansDenoising(thresh, None, 30, 7, 21)  # Denoise the image

            # Convert the preprocessed image to PIL format for Tesseract
            cropped_pil = Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))

            # Perform OCR on the cropped region
            custom_config = r'--oem 3 --psm 6'  # You can try other psm values like --psm 3, --psm 7
            text = pytesseract.image_to_string(cropped_pil, config=custom_config)

            # Draw the bounding box on the image
            cv2.rectangle(img_rgb, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Overlay the text on the image (adjust position if necessary)
            cv2.putText(img_rgb, text.strip(), (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Append the extracted text and region coordinates
            texts.append({"region": [x_min, y_min, x_max, y_max], "text": text.strip()})

            # Print the extracted text for each region
            print(f"Extracted Text from Region ({x_min}, {y_min}, {x_max}, {y_max}):")
            print(text.strip())

        return JSONResponse(content={"extracted_texts": texts})
    except Exception as e:
        return JSONResponse(content={"error": str(e)})

@app.get("/")
def read_root():
    return {"message": "Welcome to the Document Detection API!"}

if __name__ == "__main__":
    import uvicorn
    # Run the API server
    uvicorn.run(app, host="127.0.0.1", port=8000)
