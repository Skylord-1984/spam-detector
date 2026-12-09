import joblib
from preprocess import clean

model = joblib.load("spam_model.joblib")

def predict(text):
    return model.predict([clean(text)])[0]

def test_obvious_spam():
    assert predict("WINNER!! You have won a $1000 prize. Call now to claim, limited offer!") == 1

def test_normal_message():
    assert predict("Hey, are we still meeting for lunch tomorrow?") == 0

def test_empty_text_does_not_crash():
    assert predict("") in (0, 1)