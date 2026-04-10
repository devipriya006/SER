import os
import librosa
import numpy as np

def extract_features(audio_file):
    if not os.path.exists(audio_file):
        print(f"Warning: {audio_file} does not exist.")
        return None
    
    try:
        # Load the audio file
        y, sr = librosa.load(audio_file, sr=None)
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Compute the mean of the MFCC features
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        return mfccs_mean
    except Exception as e:
        print(f"Error processing {audio_file}: {e}")
        return None