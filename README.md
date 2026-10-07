# Right Meow: Cat Vocalization Classification

Deep-learning audio classification project that predicts the behavioral context of cat vocalizations from audio recordings.

The project converts raw cat vocalizations into MFCC audio features and trains a convolutional neural network (CNN) to classify each recording into one of three behavioral contexts:

- Waiting for Food
- Isolation in an Unfamiliar Environment
- Brushing

## Model Performance

The CNN evaluation in the project notebook reports:

- **78.79% validation accuracy**
- **0.7586 macro-averaged F1 score** on the test set
- **0.9172 macro-averaged AUC-ROC** (one-vs-rest) on the test set

The notebook also explores a CNN-LSTM architecture for modeling temporal dependencies in the audio sequence.

## Dataset

The project uses the Cat Meow Classification dataset, derived from academic research and distributed through Kaggle.

The dataset contains **440 labeled cat-vocalization recordings**.

| Split | Samples |
| --- | ---: |
| Training | 308 |
| Validation | 66 |
| Test | 66 |

## Audio Processing Pipeline

```text
Raw WAV audio
    ↓
Resample to 16 kHz
    ↓
Extract 40 MFCC features
    ↓
Pad / truncate to 175 time steps
    ↓
CNN feature extraction
    ↓
Dense classifier
    ↓
Behavioral-context prediction
```

Each recording is converted to a fixed **40 × 175 MFCC representation** with a channel dimension for CNN input.

## CNN Architecture

The TensorFlow/Keras model uses three convolutional feature-extraction blocks followed by a fully connected classifier:

- Conv2D layers with 32, 64, and 128 filters
- ReLU activations
- Max pooling
- Dropout regularization
- 512-unit dense layer
- Softmax output for three-class classification

Training uses the Adam optimizer, categorical cross-entropy loss, model checkpointing, and early stopping.

## Technologies

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
project.ipynb
    Data loading, MFCC feature extraction, model training,
    evaluation, and CNN-LSTM experimentation

best_cat_meow_model.keras
    Saved trained model

dataset/
    Audio recordings used for training and evaluation

extras/
    Additional vocalization and sequence data
```

## Running the Project

Clone the repository:

```bash
git clone https://github.com/Jacobtent/right-meow.git
cd right-meow
```

Open `project.ipynb` in Jupyter Notebook or JupyterLab, install the Python libraries imported by the notebook, and run the cells in sequence.

## Evaluation

The notebook evaluates predictions using metrics appropriate for multi-class classification, including:

- Validation accuracy
- Macro-averaged F1 score
- Macro-averaged AUC-ROC

These metrics provide complementary views of overall classification performance and class-balanced predictive quality.

## Future Improvements

Potential extensions include:

- Data augmentation for improved generalization
- Systematic hyperparameter tuning
- Additional audio representations
- Expanded behavioral classes
- Further CNN-RNN/LSTM experimentation
- Deployment of the trained model behind an inference API

## Author

**Jacob Tennant**  
M.S. Computer Science — Artificial Intelligence & Data Analytics  
Virginia Tech
