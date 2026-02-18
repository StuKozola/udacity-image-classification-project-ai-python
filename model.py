import torch
import torch.nn as nn
from torchvision import models


class VGGClassifier:
    """VGG classifier with custom architecture for flower classification."""

    def __init__(self, arch='vgg16', num_classes=102, hidden_units=4096, dropout_rate=0.5):
        """
        Initialize the VGG classifier.

        Args:
            arch (str): Model architecture to use. Options: 'vgg11', 'vgg13', 'vgg16', 'vgg19'. Default: 'vgg16'
            num_classes (int): Number of output classes. Default: 102
            hidden_units (int): Number of hidden units in the classifier. Default: 4096
            dropout_rate (float): Dropout rate for regularization. Default: 0.5
        """
        self.arch = arch
        self.num_classes = num_classes
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        self.model = self._build_model()

    def _build_model(self):
        """Build and configure the VGG model with custom classifier."""
        # Load pre-trained VGG model
        model_func = getattr(models, self.arch)
        model = model_func(pretrained=True)

        # Freeze parameters so we don't backprop through them
        self._freeze_parameters(model)

        # Define a new classifier
        classifier = nn.Sequential(
            nn.Linear(25088, self.hidden_units),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_units, 1024),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(1024, self.num_classes),
            nn.LogSoftmax(dim=1)
        )

        model.classifier = classifier

        # Move model to device
        model.to(self.device)

        return model

    def _freeze_parameters(self, model):
        """Freeze all model parameters to prevent backpropagation."""
        for param in model.parameters():
            param.requires_grad = False

    def get_model(self):
        """Return the model."""
        return self.model

    def get_device(self):
        """Return the device the model is on."""
        return self.device

    def train_model(self, criterion, optimizer, train_loader, valid_loader, epochs=5):
        """
        Train the model and track loss and accuracy on validation set.

        Args:
            criterion: Loss function.
            optimizer: Optimization algorithm.
            train_loader: DataLoader for training data.
            valid_loader: DataLoader for validation data.
            epochs (int): Number of training epochs. Default: 5

        Returns:
            tuple: Lists of training losses and validation losses.
        """
        train_losses, valid_losses = [], []

        for epoch in range(epochs):
            self.model.train()
            running_loss = 0

            # Training loop
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            # Validation loop
            self.model.eval()
            valid_loss = 0
            accuracy = 0

            with torch.no_grad():
                for inputs, labels in valid_loader:
                    inputs, labels = inputs.to(
                        self.device), labels.to(self.device)

                    outputs = self.model(inputs)
                    loss = criterion(outputs, labels)
                    valid_loss += loss.item()

                    # Calculate accuracy
                    ps = torch.exp(outputs)
                    top_p, top_class = ps.topk(1, dim=1)
                    equals = top_class == labels.view(*top_class.shape)
                    accuracy += torch.mean(equals.type(torch.FloatTensor)).item()

            # Calculate average losses
            train_loss = running_loss / len(train_loader)
            valid_loss = valid_loss / len(valid_loader)
            valid_accuracy = accuracy / len(valid_loader)

            train_losses.append(train_loss)
            valid_losses.append(valid_loss)

            print(f"Epoch {epoch+1}/{epochs}.. "
                  f"Train loss: {train_loss:.3f}.. "
                  f"Valid loss: {valid_loss:.3f}.. "
                  f"Valid accuracy: {valid_accuracy:.3f}")

        return train_losses, valid_losses

    def test_model(self, criterion, test_loader):
        """
        Test the model on the test dataset.

        Args:
            criterion: Loss function.
            test_loader: DataLoader for test data.

        Returns:
            tuple: Test loss and test accuracy.
        """
        self.model.eval()
        test_loss = 0
        accuracy = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                test_loss += loss.item()

                # Calculate accuracy
                ps = torch.exp(outputs)
                top_p, top_class = ps.topk(1, dim=1)
                equals = top_class == labels.view(*top_class.shape)
                accuracy += torch.mean(equals.type(torch.FloatTensor)).item()

        # Calculate average loss and accuracy
        test_loss = test_loss / len(test_loader)
        test_accuracy = accuracy / len(test_loader)

        print(f"Test Loss: {test_loss:.3f}")
        print(f"Test Accuracy: {test_accuracy:.3f}")

        return test_loss, test_accuracy

    def save_checkpoint(self, class_to_idx, optimizer, epochs, learning_rate=0.001, checkpoint_path='checkpoint.pth'):
        """
        Save the model checkpoint.

        Args:
            class_to_idx (dict): Mapping of class names to indices.
            optimizer: Optimizer used during training.
            epochs (int): Number of training epochs.
            learning_rate (float): Learning rate used during training. Default: 0.001
            checkpoint_path (str): Path to save the checkpoint. Default: 'checkpoint.pth'
        """
        # Attach class_to_idx to the model
        self.model.class_to_idx = class_to_idx

        # Create checkpoint dictionary
        checkpoint = {
            'arch': self.arch,
            'classifier': self.model.classifier,
            'state_dict': self.model.state_dict(),
            'class_to_idx': self.model.class_to_idx,
            'optimizer_state': optimizer.state_dict(),
            'epochs': epochs,
            'learning_rate': learning_rate
        }

        # Save the checkpoint
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved successfully to '{checkpoint_path}'")

    @staticmethod
    def load_checkpoint(checkpoint_path):
        """
        Load a checkpoint and rebuild the model.

        Args:
            checkpoint_path (str): Path to the checkpoint file.

        Returns:
            VGGClassifier: The rebuilt classifier with loaded weights.
        """
        # Load the checkpoint
        checkpoint = torch.load(checkpoint_path)

        # Extract checkpoint information
        arch = checkpoint['arch']
        class_to_idx = checkpoint['class_to_idx']

        # Create a new VGGClassifier instance
        classifier = VGGClassifier(arch=arch, num_classes=len(class_to_idx))

        # Load the state dict
        classifier.model.load_state_dict(checkpoint['state_dict'])

        # Load the class_to_idx mapping
        classifier.model.class_to_idx = class_to_idx

        print(f"Model loaded successfully from '{checkpoint_path}'")
        print(f"Architecture: {arch}")
        print(f"Number of classes: {len(class_to_idx)}")
        print(f"Trained for {checkpoint['epochs']} epochs")

        return classifier

    def print_model_info(self):
        """Print model information."""
        print(f"Using device: {self.device}")
        print(f"Model architecture:\n{self.model.classifier}")


# Create model instance
if __name__ == "__main__":
    # Example: Create a VGG16 classifier (default)
    classifier = VGGClassifier(arch='vgg16', num_classes=102)
    classifier.print_model_info()

    # Example: Create a VGG13 classifier
    # classifier = VGGClassifier(arch='vgg13', num_classes=102)
    # classifier.print_model_info()
