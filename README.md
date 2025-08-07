# Diffusion Model on MNIST with Keras

This project implements a **Denoising Diffusion Probabilistic Model (DDPM)** trained on the **MNIST dataset** using **TensorFlow/Keras**. A simplified **U-Net** architecture is used as the denoising network.

After training for **40 epochs**, the model is able to generate high-quality handwritten digits resembling those in MNIST.
**Sample output:**

![Generated Samples](https://res.cloudinary.com/dwhlihfnn/image/upload/v1754585325/generated_sample_jhmlfk.png)
## Project Highlights

- Implemented DDPM from scratch using Keras
- Trained on MNIST with 40 epochs
- Sinusoidal time embeddings
- Lightweight U-Net architecture with residual blocks
- Supports image sampling from pure noise
- Visualization of generated samples

## Model Overview

- **Diffusion process**: gradually adds Gaussian noise to the image.
- **Reverse process**: a U-Net model learns to remove noise and recover the image.
- **Training objective**: Mean Squared Error (MSE) between added noise and predicted noise.
- **Time embedding**: Sinusoidal embedding of time steps inspired by transformer architectures.

## Dependencies

- TensorFlow / Keras
- NumPy
- Matplotlib

Install them via:

```bash
pip install tensorflow matplotlib numpy
