import argparse
import torch
import numpy as np
import json

from model import VGGClassifier
from data import DataManager


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Predict flower name from an image'
    )

    # Required arguments
    parser.add_argument('input',
                        help='Path to the image file for prediction')

    parser.add_argument('checkpoint',
                        help='Path to the model checkpoint file')

    # Optional arguments
    parser.add_argument('--top_k',
                        type=int,
                        default=1,
                        help='Return top K most likely classes (default: 1)')

    parser.add_argument('--category_names',
                        default=None,
                        help='Path to JSON file mapping category indices to flower names')

    parser.add_argument('--gpu',
                        action='store_true',
                        help='Use GPU for inference if available')

    return parser.parse_args()


def load_category_names(filepath):
    """Load category name mapping from JSON file."""
    try:
        with open(filepath, 'r') as f:
            cat_to_name = json.load(f)
        return cat_to_name
    except FileNotFoundError:
        print(f"Warning: Category names file '{filepath}' not found.")
        return {}


def predict(image_path, classifier, top_k=1):
    """
    Predict the flower class from an image.

    Args:
        image_path (str): Path to the image file.
        classifier (VGGClassifier): Trained classifier object.
        top_k (int): Number of top predictions to return.

    Returns:
        tuple: (probabilities, classes) - Arrays of top K probabilities and class indices.
    """
    # Process the image
    processed_image = DataManager.process_image(image_path)

    # Convert numpy array to torch tensor and add batch dimension
    image_tensor = torch.from_numpy(processed_image).unsqueeze(0).float()

    # Move to the same device as the model
    device = classifier.get_device()
    image_tensor = image_tensor.to(device)

    # Get the model and set to evaluation mode
    model = classifier.get_model()
    model.eval()

    # Forward pass
    with torch.no_grad():
        log_ps = model(image_tensor)
        ps = torch.exp(log_ps)

    # Get top K probabilities and classes
    top_probs, top_indices = ps.topk(top_k, dim=1)

    # Convert to numpy and squeeze to remove batch dimension
    top_probs = top_probs.cpu().numpy()[0]
    top_indices = top_indices.cpu().numpy()[0]

    return top_probs, top_indices


def idx_to_class(idx, class_to_idx):
    """
    Convert class index to class name.

    Args:
        idx (int): Class index.
        class_to_idx (dict): Mapping of class names to indices.

    Returns:
        str: Class name.
    """
    # Create reverse mapping: index to class
    idx_to_cls = {v: k for k, v in class_to_idx.items()}
    return idx_to_cls.get(int(idx), str(idx))


def main():
    """Main prediction function."""
    # Parse arguments
    args = parse_arguments()

    print("=" * 60)
    print("Flower Classification Prediction")
    print("=" * 60)
    print(f"Image: {args.input}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Top K: {args.top_k}")
    print("=" * 60)

    # Load category names if provided
    cat_to_name = {}
    if args.category_names:
        cat_to_name = load_category_names(args.category_names)
        print(
            f"Loaded {len(cat_to_name)} category names from {args.category_names}")

    # Load the model from checkpoint
    print("\nLoading model from checkpoint...")
    try:
        classifier = VGGClassifier.load_checkpoint(args.checkpoint)
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    # Check GPU availability
    device = classifier.get_device()
    if args.gpu and device.type == 'cpu':
        print("Warning: GPU requested but not available. Using CPU.")
    else:
        print(f"Using device: {device}")

    # Make prediction
    print(f"\nPredicting on image: {args.input}")
    try:
        top_probs, top_indices = predict(
            args.input, classifier, top_k=args.top_k)
    except Exception as e:
        print(f"Error during prediction: {e}")
        return

    # Get class to index mapping from the loaded model
    model = classifier.get_model()
    class_to_idx = model.class_to_idx

    # Display results
    print("\n" + "=" * 60)
    print("Prediction Results:")
    print("=" * 60)

    for i, (prob, idx) in enumerate(zip(top_probs, top_indices)):
        class_name = idx_to_class(idx, class_to_idx)

        # Try to get flower name if available
        if cat_to_name:
            flower_name = cat_to_name.get(class_name, f"Class {class_name}")
        else:
            flower_name = f"Class {class_name}"

        print(f"\nRank {i+1}:")
        print(f"  Flower: {flower_name}")
        print(f"  Probability: {prob*100:.4f}%")

    print("\n" + "=" * 60)

    # Return top prediction
    top_prob = top_probs[0]
    top_idx = top_indices[0]
    top_class = idx_to_class(top_idx, class_to_idx)
    top_flower = cat_to_name.get(
        top_class, f"Class {top_class}") if cat_to_name else f"Class {top_class}"

    print(f"\nTop Prediction: {top_flower} ({top_prob*100:.4f}%)")


if __name__ == '__main__':
    main()
