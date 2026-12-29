# Titanic survival estimate

A Streamlit app that estimates a passenger's chance of survival from ticket class, sex, age and fare.

## Files
- `app.py`: the web app
- `train.py`: trains and saves the model
- `titanic.csv`: training data (from the seaborn-data repository)
- `model.joblib`: the saved model
- `requirements.txt`: pinned packages

## Run locally (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py

To retrain: `python train.py`

## Deploy
1. Create a public GitHub repository and upload these files to its top level.
2. In Streamlit Community Cloud, create an app from the repository with `app.py` as the main file.
3. Under Advanced settings, choose Python 3.12.
4. Open the public link on your phone and make a prediction.

## Links
- Live app: (add after deploying)
- Screenshot: (add your prediction screenshot)
