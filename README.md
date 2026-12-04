# AI Disaster Video Classifier

This is a starter project for deploying your trained five-class video-frame classifier with Streamlit.

## Files to add

Place these files in the same folder as `app.py`:

- `disaster_classifier_5class.keras` — your trained Keras model
- `disaster_classifier_5class_labels.json` — class names in the same order used during training

The labels JSON template in this ZIP lists:
`earthquake`, `fire`, `flood`, `landslide`, `normal`.

**Important:** verify that this order matches the class-index order used when training your model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy with Streamlit Community Cloud

1. Extract this ZIP on your computer.
2. Add the project files to your GitHub repository (upload the extracted files, not the ZIP itself).
3. Add your trained `.keras` model and labels JSON.
4. In Streamlit Community Cloud, create an app connected to the repository and select `app.py`.

GitHub's browser uploader has file-size limits. If the `.keras` model is too large, use Git LFS or a model-hosting option instead of trying to upload it through the browser.

## Safety note

This demo classifies sampled frames and is not an authoritative emergency detection system.
