from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import json
import requests
import tarfile
import os
import shutil
import numpy as np
from PIL import Image


class DataManager:
    """Manage data loading, preprocessing, and batch creation for flower classification."""

    def __init__(self, data_dir='flowers', batch_size=64, cat_to_name_path='cat_to_name.json'):
        """
        Initialize the DataManager.

        Args:
            data_dir (str): Root directory containing train/valid/test subdirectories. Default: 'flowers'
            batch_size (int): Batch size for dataloaders. Default: 64
            cat_to_name_path (str): Path to the category to name mapping JSON file. Default: 'cat_to_name.json'
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.train_dir = f"{data_dir}/train"
        self.valid_dir = f"{data_dir}/valid"
        self.test_dir = f"{data_dir}/test"

        # Check if data directory exists and contains required subdirectories
        if not self._check_data_availability():
            print(f"\nData directory '{data_dir}' not found or incomplete.")
            print("Downloading dataset...")
            self.download_dataset(data_dir=data_dir)

        self.data_transforms = self._define_transforms()
        self.image_datasets = self._load_datasets()
        self.dataloaders = self._create_dataloaders()
        self.cat_to_name = self._load_category_mapping(cat_to_name_path)

    def _check_data_availability(self):
        """
        Check if the data directory exists and contains the required subdirectories.

        Returns:
            bool: True if data is available, False otherwise.
        """
        # Check if the main data directory exists
        if not os.path.isdir(self.data_dir):
            return False

        # Check if all required subdirectories exist
        required_dirs = [self.train_dir, self.valid_dir, self.test_dir]
        for directory in required_dirs:
            if not os.path.isdir(directory):
                print(f"Missing directory: {directory}")
                return False

        print(f"Data available in '{self.data_dir}' directory.")
        return True

    def _define_transforms(self):
        """Define data transforms for training, validation, and testing sets."""
        return {
            'train': transforms.Compose([
                transforms.RandomRotation(30),
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [
                                     0.229, 0.224, 0.225])
            ]),
            'valid': transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [
                                     0.229, 0.224, 0.225])
            ]),
            'test': transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [
                                     0.229, 0.224, 0.225])
            ])
        }

    def _load_datasets(self):
        """Load datasets using ImageFolder."""
        return {
            'train': datasets.ImageFolder(self.train_dir, transform=self.data_transforms['train']),
            'valid': datasets.ImageFolder(self.valid_dir, transform=self.data_transforms['valid']),
            'test': datasets.ImageFolder(self.test_dir, transform=self.data_transforms['test'])
        }

    def _create_dataloaders(self):
        """Create dataloaders for training, validation, and testing."""
        return {
            'train': DataLoader(self.image_datasets['train'], batch_size=self.batch_size, shuffle=True),
            'valid': DataLoader(self.image_datasets['valid'], batch_size=self.batch_size, shuffle=False),
            'test': DataLoader(self.image_datasets['test'], batch_size=self.batch_size, shuffle=False)
        }

    def _load_category_mapping(self, cat_to_name_path):
        """Load the category to name mapping from JSON file."""
        try:
            with open(cat_to_name_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: {cat_to_name_path} not found.")
            return {}

    def get_dataloaders(self):
        """Return the dataloaders dictionary."""
        return self.dataloaders

    def get_datasets(self):
        """Return the datasets dictionary."""
        return self.image_datasets

    def get_category_names(self):
        """Return the category to name mapping."""
        return self.cat_to_name

    def get_class_to_idx(self, split='train'):
        """
        Get the class to index mapping for a specific split.

        Args:
            split (str): Data split ('train', 'valid', or 'test'). Default: 'train'

        Returns:
            dict: Mapping of class names to indices.
        """
        return self.image_datasets[split].class_to_idx

    def print_data_info(self):
        """Print information about the loaded datasets and dataloaders."""
        print(f"Data Directory: {self.data_dir}")
        print(f"Batch Size: {self.batch_size}")
        print(f"\nDataset Sizes:")
        for split in ['train', 'valid', 'test']:
            print(
                f"  {split.capitalize()}: {len(self.image_datasets[split])} images")
        print(f"\nNumber of Classes: {len(self.get_class_to_idx())}")
        print(
            f"Category to Name Mapping Loaded: {len(self.cat_to_name)} categories")

    @staticmethod
    def process_image(image):
        """
        Scales, crops, and normalizes a PIL image for a PyTorch model.

        Args:
            image: Either a PIL Image or a string path to an image file.

        Returns:
            numpy.ndarray: Processed image as a numpy array (CxHxW format).
        """
        # Open the image if a path is provided
        if isinstance(image, str):
            image = Image.open(image)

        # Resize: shortest side to 256 pixels, keeping aspect ratio
        width, height = image.size
        if width < height:
            new_width = 256
            new_height = int(256 * height / width)
        else:
            new_height = 256
            new_width = int(256 * width / height)

        image = image.resize((new_width, new_height))

        # Center crop to 224x224
        left = (new_width - 224) / 2
        top = (new_height - 224) / 2
        right = left + 224
        bottom = top + 224
        image = image.crop((left, top, right, bottom))

        # Convert to numpy array and scale to 0-1
        np_image = np.array(image) / 255.0

        # Normalize with ImageNet means and stds
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        np_image = (np_image - mean) / std

        # Reorder dimensions: PyTorch expects CxHxW, but numpy is HxWxC
        np_image = np_image.transpose((2, 0, 1))

        return np_image

    @staticmethod
    def download_dataset(data_dir='flowers', url='https://s3.amazonaws.com/content.udacity-data.com/nd089/flower_data.tar.gz'):
        """
        Download and extract the flower dataset.

        Note: This method should run only once. No need to run every time.

        Args:
            data_dir (str): Directory name where the dataset will be downloaded. Default: 'flowers'
            url (str): URL to download the dataset from. Default: Udacity flower dataset URL
        """
        folder_name = data_dir
        file_name = "flower_data.tar.gz"
        file_path = os.path.join(folder_name, file_name)

        print(f"Downloading flower dataset...")
        print(f"URL: {url}")

        # Remove the folder or symbolic link if it already exists
        try:
            if os.path.islink(folder_name) or os.path.isfile(folder_name):
                os.remove(folder_name)  # Remove the symbolic link or file
                print(f"Removed existing {folder_name} file/soft link.")
            elif os.path.isdir(folder_name):
                shutil.rmtree(folder_name)  # Remove the directory
                print(f"Removed existing {folder_name} directory.")
        except FileNotFoundError:
            pass  # If the file or directory does not exist, do nothing

        # Create the folder
        os.makedirs(folder_name, exist_ok=True)
        print(f"Created folder: {folder_name}")

        # Download the file
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()  # Raise exception for bad status codes

            # Get total file size for progress tracking
            total_size = int(response.headers.get('content-length', 0))
            print(
                f"Downloading... (Total size: {total_size / (1024**2):.2f} MB)")

            # Save the file in the data folder
            downloaded_size = 0
            with open(file_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=1024*8):
                    if chunk:
                        file.write(chunk)
                        downloaded_size += len(chunk)
                        if total_size > 0:
                            progress = (downloaded_size / total_size) * 100
                            print(f"Progress: {progress:.1f}%", end='\r')

            print(f"\nDownloaded {file_name} to {folder_name}")

        except requests.exceptions.RequestException as e:
            print(f"Error downloading the dataset: {e}")
            return False

        # Extract the file in the data folder
        try:
            if file_path.endswith("tar.gz"):
                print(f"Extracting {file_name}...")
                with tarfile.open(file_path, "r:gz") as tar:
                    tar.extractall(path=folder_name)
                print(f"Extracted {file_name} to {folder_name}")

            # Clean up by removing the tar.gz file after extraction
            os.remove(file_path)
            print(f"Removed the downloaded tar.gz file: {file_path}")
            print(f"\nDataset ready in '{folder_name}' directory!")

            return True

        except Exception as e:
            print(f"Error extracting the dataset: {e}")
            return False


# Create data manager instance
if __name__ == "__main__":
    data_manager = DataManager(data_dir='flowers', batch_size=64)
    data_manager.print_data_info()
