import os
import numpy as np
import librosa
import pytest
from src.feature_extraction import extract_mfcc_features

def test_extract_mfcc_features_valid_audio():
    audio_path = 'dataset/happy/sample_happy.wav'  # Replace with a valid audio file path
    features = extract_mfcc_features(audio_path)
    assert features.shape == (13, 44)  # Assuming a standard frame length of 44 for this example

def test_extract_mfcc_features_invalid_audio():
    audio_path = 'dataset/happy/invalid_file.wav'  # Replace with an invalid audio file path
    with pytest.raises(Exception):
        extract_mfcc_features(audio_path)

def test_extract_mfcc_features_empty_audio():
    audio_path = 'dataset/happy/empty.wav'  # Replace with a path to an empty audio file
    features = extract_mfcc_features(audio_path)
    assert features is None  # Assuming the function returns None for empty audio files

def test_extract_mfcc_features_nonexistent_file():
    audio_path = 'dataset/happy/nonexistent.wav'  # Non-existent file
    with pytest.raises(FileNotFoundError):
        extract_mfcc_features(audio_path)