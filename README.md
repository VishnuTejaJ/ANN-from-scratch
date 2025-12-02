# Artificial Neural Network from Scratch

A simple neural network implementation from scratch using NumPy for digit recognition on the MNIST dataset.

## Overview

This project implements a 2-layer neural network (one hidden layer) for handwritten digit recognition. The model is trained on the Kaggle Digit Recognizer dataset and achieves reasonable accuracy using only NumPy for all neural network operations.

## Features

- **Pure NumPy Implementation**: No deep learning frameworks required
- **ReLU Activation**: Fast and effective activation function for hidden layer
- **Softmax Output**: Multi-class classification with probability distribution
- **He Initialization**: Proper weight initialization for better convergence
- **Numerical Stability**: Softmax implementation with overflow prevention

## Architecture

- **Input Layer**: 784 neurons (28x28 pixel images)
- **Hidden Layer**: 10 neurons with ReLU activation
- **Output Layer**: 10 neurons with Softmax activation (digits 0-9)

## Dataset

The project uses the [Kaggle Digit Recognizer dataset](https://www.kaggle.com/c/digit-recognizer), which contains:

- Training data: 42,000 labeled samples
- Test data: 28,000 samples

Place the dataset in the `digit-recognizer-data/` directory:

- `train.csv` - Training data with labels
- `test.csv` - Test data for predictions
- `sample_submission.csv` - Submission format example

## Usage

### Training the Model

Run the Python script to train the model:

```bash
python ann.py
```

The script will:

1. Load and preprocess the data
2. Split into training (41,000) and validation (1,000) sets
3. Train for 500 iterations with learning rate 0.10
4. Display accuracy every 10 iterations
5. Evaluate on the validation set

### Using the Jupyter Notebook

Alternatively, explore the `ann.ipynb` notebook for interactive development and experimentation.

## Requirements

```
numpy
pandas
matplotlib
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Performance

The model typically achieves:

- **Training Accuracy**: ~85-90%
- **Validation Accuracy**: ~80-85%

## Implementation Details

### Forward Propagation

1. Compute `Z1 = W1 · X + b1`
2. Apply ReLU: `A1 = max(0, Z1)`
3. Compute `Z2 = W2 · A1 + b2`
4. Apply Softmax: `A2 = softmax(Z2)`

### Backpropagation

Uses cross-entropy loss with gradient descent to update weights and biases.

### Optimization

- **Learning Rate**: 0.10
- **Iterations**: 500
- **Optimizer**: Gradient Descent

## Project Structure

```
ANN from scratch/
├── ann.py                      # Main training script
├── ann.ipynb                   # Jupyter notebook for experimentation
├── digit-recognizer-data/      # Dataset directory
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── README.md                   # This file
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

## Future Improvements

- Add more hidden layers
- Implement mini-batch gradient descent
- Add learning rate decay
- Implement regularization (L2, dropout)
- Add momentum or Adam optimizer
- Save/load trained models

## License

MIT License - feel free to use this project for learning and experimentation.

## Author

Created as a learning project to understand neural networks from first principles.
