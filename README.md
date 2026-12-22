# Mood Reader

[Try the live app](https://mood-reader-fa9ex5iugtmnkhurjna5pp.streamlit.app/) · [GitHub repository](https://github.com/Mainak-06/mood-reader) · [Explore the code](app3.py)

Mood Reader is a Streamlit app that classifies the emotional tone of short English texts. It ranks six emotions, highlights words that influenced the prediction, and shows where the tone changes from one sentence to the next.

## Try a message with a change in tone

> I feel terrified about the exam tomorrow. I feel so happy and grateful today.

Paste both sentences into the [live demo](https://mood-reader-fa9ex5iugtmnkhurjna5pp.streamlit.app/) and select **Detect emotion**. Compare the overall prediction with **Sentence by sentence**. The first sentence expresses fear and the second expresses joy. A single label for the whole message can hide that shift.

## Example predictions

These results come from running the six built-in examples through the saved model with NLTK English stopwords. Percentages are rounded as they appear in the app.

| Example text | Top prediction | Model confidence |
| --- | --- | ---: |
| I feel so happy and grateful today | 😄 Joy | 82% |
| I feel lonely and empty without her | 😢 Sadness | 97% |
| I am furious about how they treated me | 😠 Anger | 70% |
| I feel terrified about the exam tomorrow | 😨 Fear | 87% |
| I feel so loved and cared for by my family | 🥰 Love | 46% |
| I am shocked and amazed by this news | 😲 Surprise | 100% |

**How to read the scores.** Love ranks first in the fifth example even at 46% because each of the other five emotions scores lower. The final example rounds from 99.52% to 100%. These scores describe individual predictions. They do not measure overall model accuracy.

## What the app shows

- **Emotion breakdown.** Color-coded bars show the model’s scores for all six emotions. A *Mixed feelings* note appears when the top two scores differ by fewer than 15 percentage points.
- **Influential words.** The result card highlights up to six words that contributed positively to the leading emotion.
- **Sentence-level results.** Longer messages get a separate prediction for each usable sentence, alongside the overall result.
- **Visual and audio feedback.** The page changes its colors and animations with the leading emotion. Optional sound effects play through the browser’s Web Audio API.
- **Recent checks and export.** The app shows the five most recent checks in the current session. **Save result** downloads the input text and all six scores as a text file.

## How the model works

| Stage | Method |
| --- | --- |
| Text preparation | Convert the input to lowercase, keep English letters, and remove common words using NLTK. The app falls back to scikit-learn’s English stopword list if needed. |
| Feature extraction | The saved [TF-IDF vectorizer](tfidf_vectorizer.pkl) converts the cleaned text into a sparse vector of word weights. |
| Classification | A [logistic regression classifier](log_model.pkl) estimates a probability for each class. The [emotion map](emotion_map.pkl) connects class IDs to readable labels. |
| Word attribution | For the leading class, multiply each word’s TF-IDF weight by its learned coefficient and rank the positive contributions. |

[app3.py](app3.py) handles the interface and inference. Streamlit caches the model resources, NumPy supports the score calculations, and joblib loads the saved artifacts. The app runs on Streamlit Community Cloud.

## Limitations

Mood Reader accepts up to 600 characters and assigns one of six labels to each prediction. There is no neutral class, so even a factual sentence can receive an emotional label. Cleaning removes emojis and can discard negation. Sarcasm, slang and context can also change how a person would interpret the same words.

The app estimates tone in writing. It cannot determine how the writer actually feels.

## Author

[Mainak Poddar](https://github.com/Mainak-06)
