import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Reshape, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping

# --- CONFIGURATION ---
INPUT_PATH = "../"
MODEL_PATH = "../models/"
EPOCHS = 60  # Safe to increase because EarlyStopping will catch it
BATCH_SIZE = 32

def load_and_prep_data():
    print("Loading data arrays...")
    X = np.load(os.path.join(INPUT_PATH, 'X.npy'))
    y = np.load(os.path.join(INPUT_PATH, 'y.npy'))

    X = np.expand_dims(X, axis=-1)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    np.save(os.path.join(MODEL_PATH, 'classes.npy'), encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
    
    # 🔥 UPGRADE 1: Z-Score Normalization (Crucial for stability)
    mean = np.mean(X_train)
    std = np.std(X_train)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std # Must scale test data using TRAIN mean/std to prevent data leakage!
    
    return X_train, X_test, y_train, y_test, encoder.classes_

def build_hybrid_model(input_shape, num_classes):
    model = Sequential()
    reg = regularizers.l2(0.001)

    # --- BLOCK 1: CNN (Upgraded Capacity + BatchNorm) ---
    model.add(Conv2D(64, (3, 3), padding='same', activation='relu', kernel_regularizer=reg, input_shape=input_shape))
    model.add(BatchNormalization()) # 🔥 UPGRADE 2: Stabilizes the layer
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.3))

    model.add(Conv2D(128, (3, 3), padding='same', activation='relu', kernel_regularizer=reg))
    model.add(BatchNormalization()) # 🔥 UPGRADE 2
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.4))

    # --- BLOCK 2: The Bridge ---
    model.add(Reshape((43, 10 * 128)))

    # --- BLOCK 3: LSTM (Upgraded Capacity) ---
    model.add(LSTM(64, return_sequences=False, kernel_regularizer=reg)) # 🔥 UPGRADE 3: Bigger LSTM
    model.add(BatchNormalization())
    model.add(Dropout(0.5)) 

    # --- BLOCK 4: Classification ---
    model.add(Dense(64, activation='relu', kernel_regularizer=reg))
    model.add(Dropout(0.3)) 
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        os.makedirs(MODEL_PATH)

    X_train, X_test, y_train, y_test, classes = load_and_prep_data()
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

    input_shape = X_train.shape[1:] 
    num_classes = len(classes)      
    
    model = build_hybrid_model(input_shape, num_classes)
    
    # 🔥 UPGRADE 4: Early Stopping (The Ultimate Risk Mitigator)
    # Stops training if val_loss doesn't improve for 10 epochs, and restores the best version.
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

    print("\nStarting High-Performance Training Phase...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop]
    )

    model_file = os.path.join(MODEL_PATH, 'ser_model.keras')
    model.save(model_file)
    print(f"\n✅ Model successfully trained and saved to {model_file}")