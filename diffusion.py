import tensorflow as tf
from keras import models 

class Diffusion(models.Model):
    def __init__(self, unet, image_size=28, image_chanels=1, time_steps=1000):
        super().__init__()
        self.unet = unet
        self.image_size = image_size
        self.image_chanels = image_chanels
        self.time_steps = time_steps
        self.B = tf.linspace(1e-4, 0.02, time_steps)
        self.A = 1 - self.B
        self.A_BAR = tf.math.cumprod(self.A)
    
    def train_step(self,img_batch):
        bs = tf.shape(img_batch)[0]
        t = tf.random.uniform((bs, 1), minval=0, maxval=self.time_steps, dtype=tf.int32)
        noise = tf.random.normal(tf.shape(img_batch))
    
        a_bar_t = tf.gather(self.A_BAR, tf.squeeze(t))
        a_bar_t = tf.reshape(a_bar_t, (-1, 1, 1, 1))
        img_t = tf.sqrt(a_bar_t) * img_batch + tf.sqrt(1. - a_bar_t) * noise
    
        with tf.GradientTape() as tape:
            pred = self.unet([img_t, t], training=True)
            loss = self.loss(noise, pred)
        grads = tape.gradient(loss, self.unet.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.unet.trainable_weights))
        return {"loss": loss}
    
    @tf.function
    def predict(self,inputs):
        return self.unet(inputs, training=False)

    def sample(self, num_samples=1):
        x_t = tf.random.normal((num_samples, self.image_size, self.image_size, self.image_chanels), dtype=tf.float32)
        
        for i in reversed(range(self.time_steps)):
            z = tf.zeros_like(x_t) if i == 0 else tf.random.normal((num_samples, self.image_size, self.image_size, self.image_chanels), dtype=tf.float32)
            
            t = tf.fill([num_samples, 1], i)
            pred = self.predict([x_t, t])
            
            alpha = tf.gather(self.A, i)
            alpha_bar = tf.gather(self.A_BAR, i)
            beta = tf.gather(self.B, i)
            
            x_t = (
                1.0 / tf.sqrt(alpha) *
                (x_t - ((1.0 - alpha) / tf.sqrt(1.0 - alpha_bar)) * pred)
                + tf.sqrt(beta) * z
            )

        return x_t