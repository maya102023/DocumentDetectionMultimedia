
import os
import cv2
import albumentations as A
from albumentations import BboxParams



original_images_path = r'C:\Users\Lenovo\Downloads\MultimediaProject\DocumentDetectionMultimedia.v7i.yolov8\train\images'
original_labels_path = r'C:\Users\Lenovo\Downloads\MultimediaProject\DocumentDetectionMultimedia.v7i.yolov8\train\labels'


transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.7),
    A.RandomCrop(height=640, width=640, p=0.5),  
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),   
    A.Resize(height=640, width=640, p=1.0)      
], bbox_params=BboxParams(format='yolo', label_fields=['class_labels']))


def read_yolo_label(label_path):
    with open(label_path, 'r') as file:
        lines = file.readlines()
    bboxes = []
    class_labels = []
    for line in lines:
        label = line.strip().split()
        class_id = int(label[0])
        bbox = list(map(float, label[1:]))
        bboxes.append(bbox)
        class_labels.append(class_id)
    return bboxes, class_labels


def save_yolo_label(label_path, bboxes, class_labels):
    with open(label_path, 'w') as file:
        for bbox, class_id in zip(bboxes, class_labels):
            bbox_line = f"{class_id} " + " ".join(map(str, bbox)) + "\n"
            file.write(bbox_line)


for filename in os.listdir(original_images_path):
    if filename.endswith('.jpg') or filename.endswith('.png'):  # Only process image files
     
        image_path = os.path.join(original_images_path, filename)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Locate the corresponding label file
        label_name = os.path.splitext(filename)[0] + '.txt'
        label_path = os.path.join(original_labels_path, label_name)

        # Skip if no label exists for the image
        if not os.path.exists(label_path):
            print(f"Label file for {filename} not found. Skipping.")
            continue

        # Read bounding boxes and class labels
        bboxes, class_labels = read_yolo_label(label_path)

        # Apply augmentations
        augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
        augmented_image = augmented['image']
        augmented_bboxes = augmented['bboxes']
        augmented_class_labels = augmented['class_labels']

        # Save augmented image and label with a unique prefix
        augmented_image_name = f"aug_{filename}"
        augmented_image_path = os.path.join(original_images_path, augmented_image_name)
        cv2.imwrite(augmented_image_path, cv2.cvtColor(augmented_image, cv2.COLOR_RGB2BGR))

        augmented_label_name = f"aug_{label_name}"
        augmented_label_path = os.path.join(original_labels_path, augmented_label_name)
        save_yolo_label(augmented_label_path, augmented_bboxes, augmented_class_labels)

        print(f"Augmented image and label saved: {augmented_image_name}, {augmented_label_name}")

print("Augmentation process completed successfully!")
