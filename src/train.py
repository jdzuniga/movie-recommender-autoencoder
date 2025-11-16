import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from config import DATA_DIR, ROOT


def load_X():
    return np.load(ROOT / DATA_DIR / "X.npy")


def train(X):
    X_train, X_val = train_test_split(X, test_size=0.15, random_state=11)
    
    input_dim = X.shape[1] 
    encoding_dim = 64
    
    # Encoder
    input_layer = layers.Input(shape=(input_dim,))
    
    encoded = layers.Dense(512, activation='relu')(input_layer) 
    encoded = layers.BatchNormalization()(encoded)
    encoded = layers.Dropout(0.3)(encoded)
    
    encoded = layers.Dense(256, activation='relu')(encoded)
    encoded = layers.BatchNormalization()(encoded)
    encoded = layers.Dropout(0.2)(encoded)
    
    #  Embedding layer
    embedding = layers.Dense(encoding_dim, activation='linear', name='embedding')(encoded)
    
    # Decoder
    decoded = layers.Dense(256, activation='relu')(embedding)
    decoded = layers.BatchNormalization()(decoded)
    decoded = layers.Dropout(0.2)(decoded)
    
    decoded = layers.Dense(512, activation='relu')(decoded) 
    decoded = layers.BatchNormalization()(decoded)
    decoded = layers.Dropout(0.3)(decoded)
    
    output_layer = layers.Dense(input_dim, activation='linear')(decoded)
    
    autoencoder = models.Model(inputs=input_layer, outputs=output_layer)
    encoder = models.Model(inputs=input_layer, outputs=embedding)
    
    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='mse',
        metrics=['mae'] 
    )
    
    autoencoder.summary()
    
    # ----- Callbacks -----
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=10,  
        restore_best_weights=True
    )
    
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=5, 
        min_lr=1e-6
    )
    
    # ----- Training -----
    history = autoencoder.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=200,
        batch_size=128,
        shuffle=True,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    return encoder, autoencoder, history 


def main():
    X = load_X()

    encoder, *_ = train(X)

    movie_embeddings = encoder.predict(X, batch_size=256)

    similarity_matrix = cosine_similarity(movie_embeddings)

    np.save(ROOT / DATA_DIR / "similarity_matrix.npy", similarity_matrix)



if __name__ == "__main__":
    main()
