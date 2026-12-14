# CIFAR-10 Image Classification using PyTorch

A deep learning project that classifies images into 10 categories using a Custom Convolutional Neural Network (CNN), built with PyTorch and trained locally on an NVIDIA RTX 4050 GPU.

## Project Overview

This project implements an image classification pipeline using the CIFAR-10 dataset. It covers dataset preparation, image preprocessing, CNN architecture design, GPU-accelerated training, validation, evaluation and model saving.

The primary objective was to understand and implement a CNN from scratch rather than relying entirely on pretrained models.

## Tech Stack

- **Language:** Python 3.12
- **Deep Learning:** PyTorch 2.10
- **Computer Vision:** Torchvision
- **Data Visualization:** Matplotlib
- **Numerical Computing:** NumPy
- **Evaluation:** PyTorch
- **Environment:** Jupyter Notebook, VS Code
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM)
- **CUDA:** 12.8

## Dataset — CIFAR-10

CIFAR-10 is a labelled image dataset containing 60,000 RGB images across 10 classes.

| Dataset | Images |
|---|---:|
| Training | 45,000 |
| Validation | 5,000 |
| Testing | 10,000 |
| Total | 60,000 |

**Classes:**
Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship and Truck.

Image dimensions: `32 × 32 × 3`

Dataset source: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

The dataset is downloaded automatically using Torchvision.

## CNN Architecture

A custom CNN was implemented using PyTorch's `nn.Module`.

### Architecture

1. **Convolutional Block 1**
   - Conv2d: 3 → 32 channels
   - ReLU
   - MaxPooling

2. **Convolutional Block 2**
   - Conv2d: 32 → 64 channels
   - ReLU
   - MaxPooling

3. **Convolutional Block 3**
   - Conv2d: 64 → 128 channels
   - ReLU
   - MaxPooling

4. **Classifier**
   - Flatten
   - Fully Connected: 2048 → 128
   - ReLU
   - Output Layer: 128 → 10

The model produces 10 logits corresponding to the CIFAR-10 classes.

## Preprocessing

- Converted images into PyTorch tensors using `ToTensor()`.
- Normalized RGB channels using CIFAR-10 mean and standard deviation.
- Used a batch size of 128.
- Created separate training, validation and test datasets.

## Training

The model was trained using:

- **Loss Function:** CrossEntropyLoss
- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Training Epochs:** 20
- **Batch Size:** 128
- **Device:** CUDA-enabled NVIDIA RTX 4050

Training included forward propagation, loss calculation, backpropagation and optimizer updates.

Validation was performed after every epoch, and the best model checkpoint was saved based on validation accuracy.

## Results

### Model Performance

| Metric | Result |
|---|---:|
| Final Training Accuracy | 92.34% |
| Best Validation Accuracy | 75.68% |
| Test Accuracy | **75.45%** |

The final model was evaluated on the untouched 10,000-image test dataset.

### Observations

The model showed a noticeable gap between training and validation accuracy, indicating overfitting.

The best validation checkpoint was retained for final test evaluation.

## Evaluation

The project includes:

- Test accuracy calculation
- Confusion matrix
- Per-class precision
- Per-class recall
- Per-class F1-score
- Individual image predictions

## Project Structure

```text
Image-Classification/
│
├── data/                         # CIFAR-10 dataset (not uploaded)
│
├── notebooks/
│   └── image_classification.ipynb
│
├── models/
│   ├── best_custom_cnn.pth
│   └── custom_cnn_final.pth
│
├── outputs/
│   └── confusion_matrix.png
│
├── src/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/cifar10-image-classification.git

cd cifar10-image-classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

**Note:** The original environment uses CUDA-enabled PyTorch wheels. For other systems, install a compatible PyTorch build from [the official PyTorch installation page](https://pytorch.org/get-started/locally/).

### 5. Run the notebook

Open `notebooks/image_classification.ipynb` in Jupyter Notebook or VS Code and execute the cells.

## Model Loading

The trained model weights and checkpoint information are saved in the `models/` directory.

The model can be loaded using:

```python
checkpoint = torch.load(
    "models/custom_cnn_final.pth",
    map_location=device,
    weights_only=True
)

model = CustomCNN().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()
```

## Future Improvements

- Reduce overfitting using data augmentation and regularization.
- Experiment with learning-rate scheduling.
- Improve custom CNN architecture.
- Implement transfer learning using ResNet18.
- Experiment with MobileNetV3.
- Compare custom CNN and pretrained architectures.

## Key Learnings

Through this project, I gained practical experience with:

- PyTorch tensors and image preprocessing.
- Convolutional neural networks.
- Feature extraction and pooling.
- Forward propagation and backpropagation.
- Loss functions and optimizers.
- GPU-accelerated deep learning.
- Training and validation workflows.
- Model evaluation and inference.
- Saving and loading trained models.

---

**Built with Python and PyTorch.**
