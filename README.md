# Cat vs Dog Image Classifier

A Flask web app that classifies a photo as a cat or a dog. Choose a JPG or PNG to preview it, then click **Predict** to see the result alongside the photo.

## How it works

- Flask resizes the uploaded photo to 128 × 128 pixels and scales its pixel values to 0–1.
- A MobileNetV2 model uses features learned from ImageNet and a classification layer trained on 18,610 cat and dog photos.
- A score above 0.50 predicts **Dog**. A score of 0.50 or below predicts **Cat**.

## Results

I compared two models on the same 2,326 held-out test images.

| Model | Test accuracy |
|---|---:|
| Custom CNN with a tuned cutoff | 71.11% |
| MobileNetV2 with transfer learning | 98.19% |

MobileNetV2 correctly classified 1,132 of 1,160 cats and 1,152 of 1,166 dogs.

## Run locally on Windows

Download or clone this repository. Open PowerShell in the folder containing `app.py` and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install flask tensorflow==2.22.0
.\.venv\Scripts\python.exe .\app.py
```

Open http://127.0.0.1:5000 in your browser and choose a photo.

## Technologies

Python, TensorFlow, Keras, Flask, HTML, CSS, and JavaScript. Model training and evaluation were done in Google Colab.

## Limitation

The model gives one label per image. It is designed for photos showing one cat or one dog.
