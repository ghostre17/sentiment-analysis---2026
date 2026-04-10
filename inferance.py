import tensorflow as tf 
import numpy as np

lstm_sentiment_analysis = tf.keras.models.load_model("lstm_sentiment_analysis.keras")

with open("tokenizer.json", "r", encoding="utf-8") as f:
    tokenizer_data = f.read()
    
    
tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_data)
    
texts = []

text_input = input("Input comment: ")
texts.append(text_input)

seq = tokenizer.texts_to_sequences(texts)

pad = tf.keras.preprocessing.sequence.pad_sequences(
    seq,
    maxlen=60,
    padding='post',
    truncating='post'
)

pred = lstm_sentiment_analysis.predict(pad)

labels = ['negative', 'neutral', 'positive']
labels = labels[np.argmax(pred)]

print(labels)