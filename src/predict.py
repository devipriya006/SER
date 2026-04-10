import os
import numpy as np
import librosa
import sounddevice as sd
from tensorflow.keras.models import load_model
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
MODEL_PATH = "../models/ser_model.keras"
CLASSES_PATH = "../models/classes.npy"
MAX_PAD_LEN = 174      # The 3-second window our AI expects
HOP_LEN = 87           # 50% overlap for the sliding window
N_MFCC = 40
DURATION = 6           # 🔥 Upgraded to 6 seconds!
SAMPLE_RATE = 22050

def record_audio():
    print(f"\n🎤 Recording for {DURATION} seconds... Take your time and speak!")
    audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()  
    print("✅ Recording complete. Analyzing...")
    return np.squeeze(audio_data)

def get_sliding_windows(audio):
    """Converts a long audio clip into multiple 3-second overlapping chunks."""
    # 1. Extract the giant MFCC for the whole 6 seconds
    mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    
    # 2. Normalize the entire clip
    mfccs = (mfccs - np.mean(mfccs)) / np.std(mfccs)
    
    chunks = []
    
    # 3. If they spoke for less than 3 seconds somehow, just pad it normally
    if mfccs.shape[1] < MAX_PAD_LEN:
        pad_width = MAX_PAD_LEN - mfccs.shape[1]
        padded = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        chunks.append(padded)
    else:
        # 4. SLIDING WINDOW: Chop the giant MFCC into overlapping 174-frame chunks
        for i in range(0, mfccs.shape[1] - MAX_PAD_LEN + 1, HOP_LEN):
            chunk = mfccs[:, i:i + MAX_PAD_LEN]
            chunks.append(chunk)
            
    return np.array(chunks)

def predict_live():
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found!")
        return
        
    model = load_model(MODEL_PATH)
    classes = np.load(CLASSES_PATH)
    
    # 1. Record 6 seconds of audio
    audio = record_audio()
    
    # 2. Chop into multiple 3-second windows
    # Shape becomes: (Number of Chunks, 40, 174)
    features = get_sliding_windows(audio)
    
    # 3. Reshape for CNN (Number of Chunks, 40, 174, 1)
    features = np.expand_dims(features, axis=-1)
    
    # 4. Predict on ALL chunks at the same time
    chunk_predictions = model.predict(features, verbose=0)
    
    # 5. Average the predictions together
    # If Chunk 1 says "Sad 80%" and Chunk 2 says "Sad 90%", the average is 85%
    final_prediction = np.mean(chunk_predictions, axis=0)
    
    # 6. Get the winner
    predicted_index = np.argmax(final_prediction)
    confidence = final_prediction[predicted_index] * 100
    predicted_emotion = classes[predicted_index]
    
    print(f"\n🧠 Final AI Analysis (Averaged over {len(features)} audio frames):")
    print(f"Detected Emotion : [{predicted_emotion.upper()}]")
    print(f"Confidence       : {confidence:.2f}%")
    
    # Optional: Print the runner-up emotion to see what else it heard
    sorted_indices = np.argsort(final_prediction)[::-1]
    runner_up = classes[sorted_indices[1]]
    runner_up_conf = final_prediction[sorted_indices[1]] * 100
    print(f"Runner-Up        : [{runner_up.upper()}] ({runner_up_conf:.2f}%)")

if __name__ == '__main__':
    predict_live()