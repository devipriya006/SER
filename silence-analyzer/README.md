# Silence Analyzer for Speech Emotion Recognition

## Overview
The Silence Analyzer is a machine learning project designed for speech emotion recognition. It utilizes audio files categorized into different emotions (happy, sad, angry, neutral) to train a model that can predict emotions based on audio input. The project leverages libraries such as `librosa`, `numpy`, and `scikit-learn` for audio processing and machine learning tasks.

## Project Structure
```
silence-analyzer
├── dataset
│   ├── happy
│   ├── sad
│   ├── angry
│   └── neutral
├── src
│   ├── data_loader.py
│   ├── feature_extraction.py
│   ├── model.py
│   ├── predict.py
│   └── utils.py
├── tests
│   ├── test_data_loader.py
│   ├── test_feature_extraction.py
│   └── test_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation
To set up the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd silence-analyzer
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage
1. Prepare your dataset by placing audio files in the appropriate folders within the `dataset` directory.
2. Run the data loading script to load audio files:
   ```
   python src/data_loader.py
   ```

3. Extract features from the audio files:
   ```
   python src/feature_extraction.py
   ```

4. Train the emotion recognition model:
   ```
   python src/model.py
   ```

5. Make predictions on new audio files:
   ```
   python src/predict.py
   ```

## Testing
Unit tests are provided to ensure the functionality of the project. To run the tests, use:
```
pytest tests/
```

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for details.