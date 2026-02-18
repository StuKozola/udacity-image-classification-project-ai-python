import argparse
import torch
import torch.nn as nn
from torch import optim

from model import VGGClassifier
from data import DataManager


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Train a new network on a data set'
    )

    # Required arguments
    parser.add_argument('data_directory',
                        help='Path to the data directory')

    # Optional arguments
    parser.add_argument('--save_dir',
                        default='checkpoints',
                        help='Directory to save checkpoints (default: checkpoints)')

    parser.add_argument('--arch',
                        default='vgg16',
                        choices=['vgg11', 'vgg13', 'vgg16', 'vgg19'],
                        help='Model architecture (default: vgg16)')

    parser.add_argument('--learning_rate',
                        type=float,
                        default=0.001,
                        help='Learning rate for optimizer (default: 0.001)')

    parser.add_argument('--hidden_units',
                        type=int,
                        default=4096,
                        help='Number of hidden units in classifier (default: 4096)')

    parser.add_argument('--epochs',
                        type=int,
                        default=5,
                        help='Number of epochs for training (default: 5)')

    parser.add_argument('--gpu',
                        action='store_true',
                        help='Use GPU for training if available')

    parser.add_argument('--batch_size',
                        type=int,
                        default=64,
                        help='Batch size for dataloaders (default: 64)')

    return parser.parse_args()


def main():
    """Main training function."""
    # Parse command-line arguments
    args = parse_arguments()

    print("=" * 60)
    print("Flower Classification Model Training")
    print("=" * 60)
    print(f"Data Directory: {args.data_directory}")
    print(f"Architecture: {args.arch}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Hidden Units: {args.hidden_units}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    data_manager = DataManager(
        data_dir=args.data_directory,
        batch_size=args.batch_size
    )
    data_manager.print_data_info()

    dataloaders = data_manager.get_dataloaders()
    class_to_idx = data_manager.get_class_to_idx('train')

    # Create model
    print("\nBuilding model...")
    classifier = VGGClassifier(
        arch=args.arch,
        num_classes=len(class_to_idx),
        hidden_units=args.hidden_units
    )
    classifier.print_model_info()

    # Set device
    device = classifier.get_device()
    if args.gpu and device.type == 'cpu':
        print("\nWarning: GPU requested but not available. Using CPU.")
    else:
        print(f"\nUsing device: {device}")

    # Set up loss function and optimizer
    criterion = nn.NLLLoss()
    model = classifier.get_model()

    # Only train the classifier, not the feature extractor
    optimizer = optim.Adam(model.classifier.parameters(),
                           lr=args.learning_rate)

    # Train the model
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    train_losses, valid_losses = classifier.train_model(
        criterion=criterion,
        optimizer=optimizer,
        train_loader=dataloaders['train'],
        valid_loader=dataloaders['valid'],
        epochs=args.epochs
    )

    # Test the model
    print("\n" + "=" * 60)
    print("Testing Model on Test Set...")
    print("=" * 60)
    test_loss, test_accuracy = classifier.test_model(
        criterion=criterion,
        test_loader=dataloaders['test']
    )
    print(f"\nFinal Test Accuracy: {test_accuracy*100:.2f}%")

    # Save checkpoint
    print("\n" + "=" * 60)
    print("Saving Model Checkpoint...")
    print("=" * 60)

    checkpoint_path = f"{args.save_dir}/checkpoint_{args.arch}.pth"

    # Create save directory if it doesn't exist
    import os
    os.makedirs(args.save_dir, exist_ok=True)

    classifier.save_checkpoint(
        class_to_idx=class_to_idx,
        optimizer=optimizer,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        checkpoint_path=checkpoint_path
    )

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"Checkpoint saved to: {checkpoint_path}")


if __name__ == '__main__':
    main()
