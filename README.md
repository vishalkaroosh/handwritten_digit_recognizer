# Handwritten Digit Recognizer (Advanced)
**Author:** Vishal Karoosh (GitHub: vishalkaroosh)

This project trains a Convolutional Neural Network (CNN) on the MNIST dataset to recognize handwritten digits.
It includes training, evaluation (accuracy & confusion matrix), example predictions, and a saved model (`model.h5`).

## Files
- `handwritten_digit_recognizer.py` - Main script to train, evaluate, and save the model.
- `requirements.txt` - Python dependencies.
- `model.h5` - Saved Keras model (included if environment allowed training).
- `examples/` - Example prediction images (if generated).
- `README.md` - This file.

## Usage
1. Create a virtual environment and install requirements:
```bash
python -m venv venv
source venv/bin/activate     # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run training and evaluation:
```bash
python handwritten_digit_recognizer.py
```

3. After training, the model will be saved as `model.h5`. Use the script to load the model and predict on new images.

## Notes
- This project uses the MNIST dataset from `tensorflow.keras.datasets`.
- The included `model.h5` may be small because the model is trained for a few epochs for demonstration.
- For better accuracy, increase epochs and use data augmentation.

