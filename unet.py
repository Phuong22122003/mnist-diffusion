import tensorflow as tf
import math
import numpy as np
def sinusoidal_embedding(timesteps, dim):
    half_dim = dim // 2
    emb = np.log(10000) / (half_dim - 1)
    emb = tf.cast(tf.exp(tf.range(half_dim, dtype=tf.float32) * -emb), tf.float32)
    emb = tf.cast(timesteps, tf.float32)[:, None] * emb[None, :]
    emb = tf.concat([tf.sin(emb), tf.cos(emb)], axis=-1)
    return emb  # shape: [batch_size, dim]

# --- Residual Block with time embedding ---
def ResidualBlock(inputs, t_emb, num_filters):
    x = tf.keras.layers.Conv2D(num_filters, 3, padding='same')(inputs)
    
    # Add time embedding
    t_proj = tf.keras.layers.Dense(num_filters)(t_emb)[:, None, None, :]
    x = tf.keras.layers.Add()([x, t_proj])
    
    # Apply BatchNorm + Activation
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('swish')(x)

    # Second Conv
    x = tf.keras.layers.Conv2D(num_filters, 3, padding='same')(x)
    
    # Add time embedding again
    t_proj = tf.keras.layers.Dense(num_filters)(t_emb)[:, None, None, :]
    x = tf.keras.layers.Add()([x, t_proj])
    
    # Apply BatchNorm + Activation again
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('swish')(x)

    return x


# --- DownSample ---
def DownSample(inputs, t_emb, num_filters):
    x = ResidualBlock(inputs, t_emb, num_filters)
    skip = x  # for skip connection
    x = tf.keras.layers.MaxPool2D(pool_size=(2, 2), strides=2)(x)
    return x, skip

# --- UpSample ---
def UpSample(inputs, skip_features, t_emb, num_filters):
    x = tf.keras.layers.Conv2DTranspose(num_filters, (2, 2), strides=2, padding='same')(inputs)
    skip_features = tf.keras.layers.Resizing(x.shape[1], x.shape[2])(skip_features)  # ensure match
    x = tf.keras.layers.Concatenate()([x, skip_features])
    x = ResidualBlock(x, t_emb, num_filters)
    return x

# --- U-Net Model ---
def build_simple_unet(img_size, img_channels, base_channels=32, time_emb_dim=128):
    # Inputs
    image_input = tf.keras.layers.Input(shape=(img_size, img_size, img_channels), name="image_input")
    time_input = tf.keras.layers.Input(shape=(), dtype=tf.int64, name="time_input")

    # Time Embedding
    t_emb = tf.keras.layers.Lambda(lambda t: sinusoidal_embedding(t, time_emb_dim))(time_input)
    t_emb = tf.keras.layers.Dense(time_emb_dim, activation='swish')(t_emb)
    t_emb = tf.keras.layers.Dense(time_emb_dim, activation='swish')(t_emb)

    # Downsampling path
    x1, skip1 = DownSample(image_input, t_emb, base_channels)         # 28 → 14
    x2, skip2 = DownSample(x1, t_emb, base_channels * 2)              # 14 → 7

    # Bottleneck
    b = ResidualBlock(x2, t_emb, base_channels * 8)

    # Upsampling path
    x = UpSample(b, skip2, t_emb, base_channels * 2)                  # 7 → 14
    x = UpSample(x, skip1, t_emb, base_channels)                      # 14 → 28

    # Output layer
    output = tf.keras.layers.Conv2D(img_channels, kernel_size=1, padding="same")(x)

    return tf.keras.models.Model(inputs=[image_input, time_input], outputs=output, name="SimpleUNet")