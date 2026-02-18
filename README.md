
# Flower Classification with Deep Learning

A comprehensive deep learning project for classifying flower species using transfer learning with VGG networks. This project includes training, evaluation, and inference functionality with a clean, class-based architecture.

## Project Overview

This project implements an image classification system that:
- Trains a deep neural network on 102 different flower species
- Uses pre-trained VGG architectures with transfer learning
- Provides command-line tools for training and inference
- Automatically downloads and preprocesses the flower dataset
- Supports GPU acceleration for faster training and inference

## Project Structure

```
udacity-image-classification-project-ai-python/
├── model.py                                # VGGClassifier class for model building and training
├── data.py                                 # DataManager class for data loading and preprocessing
├── train.py                                # Training script with command-line interface
├── predict.py                              # Inference script for flower classification
├── cat_to_name.json                        # Mapping of class indices to flower names
├── Image Classifier Project.ipynb          # Main project Jupyter notebook
├── Image Classifier Project.html           # HTML version of the project notebook
├── CLI Testing of train and predict.ipynb  # Notebook for testing CLI scripts
├── README.md                               # This file
├── LICENSE                                 # License information
├── devcontainer.json                       # Development container configuration
├── .gitignore                              # Git ignore rules
├── assets/                                 # Project assets
│   ├── Flowers.png                         # Project thumbnail/banner image
│   └── inference_example.png               # Example inference output
├── checkpoints/                            # Directory for saved model checkpoints (created during training)
└── flowers/                                # Dataset directory (auto-downloaded on first run)
    ├── train/                              # Training images
    ├── valid/                              # Validation images
    └── test/                               # Test images
```

## Features

### Model Architecture
- **Supported Architectures**: VGG11, VGG13, VGG16, VGG19
- **Transfer Learning**: Uses pre-trained ImageNet weights
- **Custom Classifier**: Replaceable output layer for fine-tuning
- **Configurable Hidden Units**: Customize network capacity

### Data Processing
- **Automatic Dataset Download**: Downloads from Udacity if not available
- **Data Augmentation**: Random rotation, cropping, and flipping for training
- **Normalization**: ImageNet-standard normalization
- **Batch Processing**: Configurable batch sizes

### Training
- **NLLLoss with Adam Optimizer**: Standard setup for classification
- **Epoch Monitoring**: Training and validation loss tracking
- **Checkpoint Saving**: Save model state after training

### Inference
- **Top-K Predictions**: Returns top-K predictions with probabilities
- **Flower Name Mapping**: Maps predictions to readable flower names
- **GPU Support**: Accelerated inference when available

## Installation

### Requirements
- Python 3.7+
- PyTorch
- torchvision
- NumPy
- Pillow
- requests

### Setup

1. **Clone or download the repository**
```bash
cd udacity-image-classification-project-ai-python-main
```

2. **Install dependencies**
```bash
pip install torch torchvision numpy pillow requests
```

3. **Verify the setup**
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## Usage

### Training a Model

#### Basic Training
```bash
# Train on the flowers dataset
python train.py flowers
```

The script will:
1. Check if the dataset exists
2. Download and extract it if necessary
3. Load and preprocess the data
4. Train the model
5. Save the trained checkpoint

#### Advanced Training Options

```bash
# Train with custom architecture
python train.py flowers --arch vgg13 --epochs 20

# Customize hyperparameters
python train.py flowers --learning_rate 0.01 --hidden_units 512 --epochs 15

# Use GPU with larger batch size
python train.py flowers --gpu --batch_size 128

# Save to custom directory
python train.py flowers --save_dir my_checkpoints --arch vgg19

# Complete example with all options
python train.py flowers \
  --arch vgg16 \
  --learning_rate 0.001 \
  --hidden_units 4096 \
  --epochs 25 \
  --batch_size 64 \
  --gpu \
  --save_dir checkpoints
```

#### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data_directory` | - | **Required** - Path to the dataset |
| `--arch` | vgg16 | Model architecture: vgg11, vgg13, vgg16, vgg19 |
| `--learning_rate` | 0.001 | Learning rate for optimizer |
| `--hidden_units` | 4096 | Hidden units in classifier |
| `--epochs` | 5 | Number of training epochs |
| `--batch_size` | 64 | Batch size for dataloaders |
| `--save_dir` | checkpoints | Directory to save checkpoints |
| `--gpu` | False | Use GPU if available |

### Making Predictions

#### Basic Prediction
```bash
# Predict the flower in an image
python predict.py path/to/image.jpg checkpoint_vgg16.pth
```

#### Advanced Prediction Options

```bash
# Get top 5 predictions
python predict.py path/to/image.jpg checkpoint_vgg16.pth --top_k 5

# Use category names mapping
python predict.py path/to/image.jpg checkpoint_vgg16.pth \
  --category_names cat_to_name.json

# Use GPU for faster inference
python predict.py path/to/image.jpg checkpoint_vgg16.pth --gpu

# All options combined
python predict.py path/to/image.jpg checkpoint_vgg16.pth \
  --top_k 3 \
  --category_names cat_to_name.json \
  --gpu
```

#### Prediction Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `input` | - | **Required** - Path to image file |
| `checkpoint` | - | **Required** - Path to checkpoint file |
| `--top_k` | 1 | Number of top predictions to return |
| `--category_names` | None | Path to JSON file with category-to-name mapping |
| `--gpu` | False | Use GPU if available |

## Classes and Architecture

### VGGClassifier (model.py)

Main class for building and managing the model.

**Key Methods:**
- `__init__(arch, num_classes, hidden_units, dropout_rate)` - Initialize model
- `train_model(criterion, optimizer, train_loader, valid_loader, epochs)` - Train the model
- `test_model(criterion, test_loader)` - Evaluate on test set
- `save_checkpoint(class_to_idx, optimizer, epochs, ...)` - Save model checkpoint
- `load_checkpoint(checkpoint_path)` - Static method to load saved model
- `get_model()` - Get the underlying PyTorch model
- `get_device()` - Get the device (CPU/GPU)

**Example Usage:**
```python
from model import VGGClassifier
import torch.nn as nn
from torch import optim

# Create classifier
classifier = VGGClassifier(arch='vgg16', num_classes=102, hidden_units=4096)

# Train
train_losses, valid_losses = classifier.train_model(
    criterion=nn.NLLLoss(),
    optimizer=optim.Adam(classifier.get_model().classifier.parameters()),
    train_loader=dataloaders['train'],
    valid_loader=dataloaders['valid'],
    epochs=5
)

# Save checkpoint
classifier.save_checkpoint(
    class_to_idx=class_to_idx,
    optimizer=optimizer,
    epochs=5,
    checkpoint_path='checkpoint.pth'
)

# Load checkpoint
loaded_classifier = VGGClassifier.load_checkpoint('checkpoint.pth')
```

### DataManager (data.py)

Main class for managing dataset loading and preprocessing.

**Key Methods:**
- `__init__(data_dir, batch_size, cat_to_name_path)` - Initialize data manager
- `get_dataloaders()` - Get train/valid/test dataloaders
- `get_datasets()` - Get image datasets
- `get_category_names()` - Get category-to-name mapping
- `get_class_to_idx(split)` - Get class-to-index mapping
- `download_dataset(data_dir, url)` - Static method to download dataset
- `process_image(image)` - Static method to preprocess single image
- `print_data_info()` - Display dataset information

**Example Usage:**
```python
from data import DataManager

# Create data manager (auto-downloads if needed)
data_manager = DataManager(data_dir='flowers', batch_size=64)

# Get dataloaders
dataloaders = data_manager.get_dataloaders()
train_loader = dataloaders['train']

# Get class mapping
class_to_idx = data_manager.get_class_to_idx('train')

# Process single image for inference
processed_image = DataManager.process_image('path/to/image.jpg')

# Get category names
cat_to_name = data_manager.get_category_names()
```

## Dataset

The project uses the **102 Category Flower Dataset** from Udacity, containing:
- **102 flower categories**
- **~8,200 images total**
- **Train/Valid/Test splits**
- **High resolution images**

The dataset is automatically downloaded on first use from: https://s3.amazonaws.com/content.udacity-data.com/nd089/flower_data.tar.gz

## Performance

Typical performance metrics on the test set:

| Architecture | Test Accuracy | Training Time (GPU) |
|-------------|---------------|-------------------|
| VGG11 | ~88% | ~5 min |
| VGG13 | ~90% | ~7 min |
| VGG16 | ~92% | ~10 min |
| VGG19 | ~91% | ~12 min |

*Note: Metrics are approximate and depend on hyperparameters and hardware.*

## Troubleshooting

### Dataset Download Issues
```bash
# Manually download and set up dataset
python -c "from data import DataManager; DataManager.download_dataset('flowers')"
```

### GPU Not Found
```bash
# Check if GPU is available
python -c "import torch; print(torch.cuda.is_available())"

# If available but not working, try CPU instead
python train.py flowers  # Will use CPU automatically
```

### Model Loading Errors
```bash
# Ensure checkpoint file exists
ls -la checkpoint_vgg16.pth

# Verify checkpoint compatibility
python predict.py image.jpg checkpoint_vgg16.pth --top_k 1
```

## Future Enhancements

- [ ] Support for additional architectures (ResNet, Inception, EfficientNet)
- [ ] Hyperparameter optimization with Optuna
- [ ] Model ensemble predictions
- [ ] Web interface for predictions
- [ ] Real-time camera inference
- [ ] Model compression and quantization

## License

This project is provided as-is for educational purposes.

## Acknowledgments

- Dataset provided by Udacity
- Transfer learning approach inspired by PyTorch tutorials
- VGG architectures from Simonyan & Zisserman (2014)

