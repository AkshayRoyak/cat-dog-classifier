from pathlib import Path

import tensorflow as tf
from flask import Flask, render_template, request

app = Flask(__name__)

DOG_CUTOFF = 0.50

model_path = Path(__file__).with_name("cat_vs_dog_mobilenetv2.keras")
model = tf.keras.models.load_model(model_path, compile=False)

print("Loaded model:", model_path.name)
print("Dog cutoff:", DOG_CUTOFF)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    photo = request.files.get("photo")

    if photo is None or not photo.filename:
        return render_template("index.html", error="Please choose a photo."), 400

    try:
        image = tf.io.decode_image(
            photo.read(),
            channels=3,
            expand_animations=False
        )
    except tf.errors.InvalidArgumentError:
        return render_template(
            "index.html",
            error="Could not read that image. Please try a JPG or PNG photo."
        ), 400

    # Match the input size and pixel range used during training.
    image = tf.image.resize(image, [128, 128]) / 255.0
    batch = tf.expand_dims(image, axis=0)

    dog_score = float(model(batch, training=False)[0, 0].numpy())

    if dog_score > DOG_CUTOFF:
        prediction = "Dog"
    else:
        prediction = "Cat"

    return render_template(
        "index.html",
        prediction=prediction,
        filename=photo.filename
    )


if __name__ == "__main__":
    app.run()