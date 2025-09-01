# Cat vs Dog Classifier

A CNN-based image classifier that can distinguish between cats and dogs. This project includes both the training pipeline and a web interface for testing the model.

## Project Structure
```
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── dataset.py             # Dataset class and transforms
├── model.py               # CNN architecture
├── train.py               # Training script
├── app.py                 # Web application
├── templates/
│   └── index.html         # Web interface
└── checkpoints/           # Model checkpoints (not in repo)
    └── best_model.pth     # Trained model (299MB)
```

## Quick Start

### Option 1: Use Pre-trained Model (Recommended)
1. **Download the trained model**: [best_model.pth](https://drive.google.com/file/d/1ogagWCxNYvYQ2x5bag5i_XspfXbbaLi0/view?usp=sharing)
2. **Create the checkpoints directory**: `mkdir checkpoints`
3. **Place the model file**: Move `best_model.pth` into the `checkpoints/` folder
4. **Install dependencies**: `pip install -r requirements.txt`
5. **Run web app**: `python3 app.py`

### Option 2: Train Your Own Model
1. Get the dataset and organize it in `data/` directory
2. Install dependencies: `pip install -r requirements.txt`
3. Train the model: `python3 train.py --data_dir data --epochs 15`
4. Run web app: `python3 app.py`

## Setup

### Step 1: Get the Trained Model
1. **Download**: Click [this link](https://drive.google.com/file/d/1ogagWCxNYvYQ2x5bag5i_XspfXbbaLi0/view?usp=sharing) to download `best_model.pth`
2. **Create folder**: `mkdir checkpoints`
3. **Move file**: Place `best_model.pth` inside the `checkpoints/` folder

Your directory should look like this:
```
nn/
├── checkpoints/
│   └── best_model.pth     # Place the downloaded file here
├── app.py
├── model.py
└── ... (other files)
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Start the Web App
```bash
python3 app.py
```

### Step 4: Open in Browser
Go to: http://localhost:8080

## Model Architecture

The project uses a CNN with 4 convolutional layers, batch normalization, and dropout for regularization.

## Features

- Data augmentation (flips, rotations, color jitter)
- Batch normalization for stability
- Learning rate scheduling
- Model checkpointing
- Training visualizations
- Web interface for testing

## Training Parameters

- Batch size: 32
- Learning rate: 0.001
- Epochs: 15
- Image size: 224x224
- Optimizer: Adam with weight decay
- Loss: Cross Entropy

## Model Performance

- **Final Validation Accuracy: 89.56%**
- Training completed in 15 epochs
- Model size: ~299MB

## Troubleshooting

- **Model not found**: Ensure `checkpoints/best_model.pth` exists in the correct location
- **CUDA out of memory**: Lower batch size or image size
- **Dataset not found**: Check your dataset path and directory structure
- **Poor accuracy**: Run more epochs or adjust learning rate

## File Structure Requirements

```
nn/
├── checkpoints/           # Create this folder
│   └── best_model.pth    # Download and place here
├── app.py                 # Web application
├── model.py               # CNN model
├── templates/
│   └── index.html         # Web interface
└── requirements.txt       # Dependencies
```