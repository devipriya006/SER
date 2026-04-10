import os
import librosa
import numpy as np
import warnings

# Suppress librosa warnings to keep the terminal clean
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
DATA_PATH = "../data/"          
OUTPUT_PATH = "../"             
MAX_PAD_LEN = 174               
N_MFCC = 40                     

EMOTION_MAP = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

def extract_features(audio, sample_rate):
    """Converts a raw audio array into a padded MFCC matrix."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=N_MFCC)
    
    if mfccs.shape[1] < MAX_PAD_LEN:
        pad_width = MAX_PAD_LEN - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :MAX_PAD_LEN]
        
    return mfccs

def augment_and_extract(file_path):
    """Loads a file, creates 4 variations, and extracts features for all of them."""
    features_list = []
    
    try:
        # Load the base audio
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        
        # 1. ORIGINAL
        features_list.append(extract_features(audio, sample_rate))
        
        # 2. NOISE INJECTION (Adds a tiny bit of static)
        noise_amp = 0.005 * np.random.uniform() * np.amax(audio)
        audio_noisy = audio + noise_amp * np.random.normal(size=audio.shape[0])
        features_list.append(extract_features(audio_noisy, sample_rate))
        
        # 3. PITCH SHIFT UP (Makes the voice slightly higher)
        audio_pitch_up = librosa.effects.pitch_shift(y=audio, sr=sample_rate, n_steps=2)
        features_list.append(extract_features(audio_pitch_up, sample_rate))
        
        # 4. PITCH SHIFT DOWN (Makes the voice slightly lower)
        audio_pitch_down = librosa.effects.pitch_shift(y=audio, sr=sample_rate, n_steps=-2)
        features_list.append(extract_features(audio_pitch_down, sample_rate))
        
        return features_list
        
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None

def process_data():
    X, y = [], []
    
    print("Starting audio augmentation. This will take 10-15 minutes...")
    
    for actor_dir in os.listdir(DATA_PATH):
        actor_path = os.path.join(DATA_PATH, actor_dir)
        
        if not os.path.isdir(actor_path):
            continue
            
        for file_name in os.listdir(actor_path):
            if file_name.endswith('.wav'):
                file_path = os.path.join(actor_path, file_name)
                
                emotion_code = file_name.split('-')[2]
                emotion_label = EMOTION_MAP.get(emotion_code)
                
                # Get the 4 variations
                augmented_features = augment_and_extract(file_path)
                
                if augmented_features is not None:
                    # Add all 4 features to our dataset with the same emotion label
                    for feature in augmented_features:
                        X.append(feature)
                        y.append(emotion_label)
                    
    X = np.array(X)
    y = np.array(y)
    
    np.save(os.path.join(OUTPUT_PATH, 'X.npy'), X)
    np.save(os.path.join(OUTPUT_PATH, 'y.npy'), y)
    
    print(f"✅ Success! Extracted features for {len(X)} augmented files.")
    print(f"Saved X.npy (Features) shape: {X.shape}")
    print(f"Saved y.npy (Labels) shape: {y.shape}")

if __name__ == '__main__':
    process_data()