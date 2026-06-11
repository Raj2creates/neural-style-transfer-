import tensorflow_hub as hub
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import cv2

# Load Pretrained Style Transfer Model
print("Loading model...")
model = hub.load(
    "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
)

# Function to load and preprocess images
def load_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)

    # Add batch dimension
    img = img[tf.newaxis, :]

    return img

# Load Content and Style Images
content_image = load_image("profile.jpg")
style_image = load_image("monet.jpg")

# Display Images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(np.squeeze(content_image))
plt.title("Content Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(np.squeeze(style_image))
plt.title("Style Image")
plt.axis("off")

plt.show()

# Apply Neural Style Transfer
print("Generating stylized image...")

stylized_image = model(
    tf.constant(content_image),
    tf.constant(style_image)
)[0]

# Display Output
plt.figure(figsize=(8, 8))
plt.imshow(np.squeeze(stylized_image))
plt.title("Stylized Output")
plt.axis("off")
plt.show()

# Save Output
output = np.squeeze(stylized_image)

output = (output * 255).astype(np.uint8)

cv2.imwrite(
    "generated_image.jpg",
    cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
)

print("Image saved as generated_image.jpg")