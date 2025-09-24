import torch
from PIL import Image
import argparse
from retinaface import RetinaFace
from gazelle.model import get_gazelle_model
from gazelle.utils import visualize_heatmap
import matplotlib.pyplot as plt

def detect_faces(image_path):
    """
    Detects faces in an image using RetinaFace and returns the bounding boxes.
    """
    try:
        faces = RetinaFace.detect_faces(image_path)
        return faces
    except Exception as e:
        print(f"Could not detect faces in the image: {e}")
        return None

import os

def format_bboxes(faces, image_width, image_height):
    """
    Formats the bounding boxes from RetinaFace into the format required by Gaze-LLE.
    """
    if not faces or not isinstance(faces, dict):
        return []

    bboxes = []
    for face_key, face_info in faces.items():
        if 'facial_area' not in face_info:
            print(f"Warning: 'facial_area' not found for face {face_key}. Skipping.")
            continue

        facial_area = face_info['facial_area']
        if not isinstance(facial_area, (list, tuple)) or len(facial_area) != 4:
            print(f"Warning: 'facial_area' for face {face_key} is not a valid bounding box. Skipping.")
            continue

        x1, y1, x2, y2 = facial_area

        # Normalize the coordinates
        norm_x1 = x1 / image_width
        norm_y1 = y1 / image_height
        norm_x2 = x2 / image_width
        norm_y2 = y2 / image_height

        bboxes.append((norm_x1, norm_y1, norm_x2, norm_y2))

    return [bboxes] # The model expects a list of lists of bounding boxes

def main():
    parser = argparse.ArgumentParser(description="Gaze estimation with RetinaFace for automatic face detection.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--model_name", type=str, default="gazelle_dinov2_vitl14_inout", help="Name of the Gaze-LLE model to use.")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to the Gaze-LLE model checkpoint. If not provided, the model will be downloaded from PyTorch Hub.")
    args = parser.parse_args()

    # Load the image
    try:
        image = Image.open(args.image_path).convert("RGB")
        image_width, image_height = image.size
    except FileNotFoundError:
        print(f"Error: Image not found at {args.image_path}")
        return

    # Detect faces and format bounding boxes
    faces = detect_faces(args.image_path)
    if faces is None:
        return

    bboxes = format_bboxes(faces, image_width, image_height)

    if not bboxes or not bboxes[0]:
        print("No faces detected in the image.")
        return

    print(f"Detected {len(bboxes[0])} faces.")

    # Load Gaze-LLE model
    model, transform = get_gazelle_model(args.model_name)
    if args.ckpt_path:
        model.load_gazelle_state_dict(torch.load(args.ckpt_path, weights_only=True))
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Prepare input for Gaze-LLE
    input_data = {
        "images": transform(image).unsqueeze(dim=0).to(device),
        "bboxes": bboxes
    }

    # Perform inference
    with torch.no_grad():
        output = model(input_data)

    # Visualize the results
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    for i in range(len(bboxes[0])):
        predicted_heatmap = output["heatmap"][0][i]
        viz = visualize_heatmap(image, predicted_heatmap)
        plt.imshow(viz)
        plt.title(f"Gaze Heatmap for Person {i+1}")
        output_path = os.path.join(output_dir, f"output_{i}.png")
        plt.savefig(output_path)
        print(f"Saved visualization to {output_path}")

    print("Script finished successfully.")

if __name__ == "__main__":
    main()
