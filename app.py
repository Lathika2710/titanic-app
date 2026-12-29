"""Streamlit app: estimate a Titanic passenger's chance of survival."""
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]  # same order as train.py
CLASS_NAMES = {1: "First", 2: "Second", 3: "Third"}

st.set_page_config(page_title="Titanic survival estimate")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def input_problem(age, fare):
    """Return a message if the input is invalid, otherwise None."""
    if fare is None:
        return "Enter the fare paid."
    if not 1 <= age <= 80:
        return "Choose an age from 1 to 80."
    if not 0 < fare <= 500:
        return "Enter a fare above 0 and no more than 500 pounds."
    return None


st.title("Would this passenger have survived?")
st.write("Describe a passenger on the Titanic, then select Predict.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Run `python train.py` to create it.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check that the installed package "
             "versions match requirements.txt, or run `python train.py` again.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2,
                      format_func=CLASS_NAMES.get)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=30)
# No widget limits here, so that bad values reach our own friendly message.
fare = st.number_input("Fare paid (pounds)", value=15.0, step=1.0)

if st.button("Predict", type="primary"):
    problem = input_problem(age, fare)
    if problem:
        st.warning(problem)
    else:
        row = pd.DataFrame([[pclass, sex, age, fare]], columns=FEATURES)
        chance = model.predict_proba(row)[0][1]
        st.metric("Estimated chance of survival", f"{chance:.0%}")
        st.progress(float(chance))

st.caption("Logistic regression trained on a Titanic passenger dataset. "
           "An educational example, not advice.")
