import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pickle
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Eye for Blind", page_icon="👁️", layout="centered")
st.title("Eye for Blind")
st.write("Upload an image and the AI will generate a description of what it sees.")

# --- CONSTANTS ---
VOCAB_SIZE = 5001 
MAX_LENGTH = 35 
EMBEDDING_DIM = 256
UNITS = 512

# --- MODEL DEFINITIONS ---
class Encoder(tf.keras.Model):
    def __init__(self, embed_dim):
        super(Encoder, self).__init__()
        self.dense = tf.keras.layers.Dense(embed_dim, activation='relu')
    def call(self, features):
        return self.dense(features)

class Attention_model(tf.keras.Model):
    def __init__(self, units):
        super(Attention_model, self).__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)
    def call(self, features, hidden):
        hidden_with_time_axis = tf.expand_dims(hidden, 1)
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_with_time_axis))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = tf.reduce_sum(attention_weights * features, axis=1)
        return context_vector, attention_weights

class Decoder(tf.keras.Model):
    def __init__(self, embed_dim, units, vocab_size):
        super(Decoder, self).__init__()
        self.units = units
        self.attention = Attention_model(self.units)
        self.embed = tf.keras.layers.Embedding(vocab_size, embed_dim)
        self.gru = tf.keras.layers.GRU(self.units, return_sequences=True, return_state=True, recurrent_initializer='glorot_uniform')
        self.d1 = tf.keras.layers.Dense(self.units)
        self.d2 = tf.keras.layers.Dense(vocab_size)
        
    def call(self, x, features, hidden):
        context_vector, attention_weights = self.attention(features, hidden)
        embed = self.embed(x)
        embed = tf.concat([tf.expand_dims(context_vector, 1), embed], axis=-1)
        output, state = self.gru(embed)
        output = self.d1(output)
        output = tf.reshape(output, (-1, output.shape[2])) 
        output = self.d2(output) 
        return output, state, attention_weights
    
    def reset_state(self, batch_size):
        return tf.zeros((batch_size, self.units))

# --- CACHE THE MODELS ---
# We use @st.cache_resource so Streamlit doesn't reload the massive TF models on every click!
@st.cache_resource  # <-- Cache is turned back on!
def load_models_and_tokenizer():
    # Load Tokenizer
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
        
    # Feature Extractor
    image_model = tf.keras.applications.InceptionV3(include_top=False, weights='imagenet')
    feature_extractor = tf.keras.Model(image_model.input, image_model.layers[-1].output)
    
    # Encoder / Decoder
    encoder = Encoder(EMBEDDING_DIM)
    decoder = Decoder(EMBEDDING_DIM, UNITS, VOCAB_SIZE)
    
    # Build models with dummy data so TensorFlow knows their shapes
    dummy_features = tf.zeros((1, 64, 2048))
    dummy_hidden = decoder.reset_state(batch_size=1)
    dummy_dec_input = tf.expand_dims([tokenizer.word_index['<start>']], 0)
    
    # Pass raw 2048 through encoder to compress to 256
    encoded_dummy_features = encoder(dummy_features)
    
    # Pass the compressed 256 features to the decoder 
    decoder(dummy_dec_input, encoded_dummy_features, dummy_hidden)
    
    # Pour the raw numbers directly into the built models
    with open('encoder_weights.pkl', 'rb') as f:
        encoder.set_weights(pickle.load(f))
        
    with open('decoder_weights.pkl', 'rb') as f:
        decoder.set_weights(pickle.load(f))
    
    return tokenizer, feature_extractor, encoder, decoder

tokenizer, feature_extractor, encoder, decoder = load_models_and_tokenizer()

# --- PREPROCESSING & EVALUATION ---
def preprocess_image(image_path):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    return img

def evaluate(image_path):
    hidden = decoder.reset_state(batch_size=1)
    temp_input = tf.expand_dims(preprocess_image(image_path), 0) 
    img_tensor_val = feature_extractor(temp_input)
    img_tensor_val = tf.reshape(img_tensor_val, (img_tensor_val.shape[0], -1, img_tensor_val.shape[3]))

    features = encoder(img_tensor_val)
    dec_input = tf.expand_dims([tokenizer.word_index['<start>']], 0)
    result = []

    for i in range(MAX_LENGTH):
        predictions, hidden, _ = decoder(dec_input, features, hidden)
        predicted_id = tf.argmax(predictions[0]).numpy()
        
        if tokenizer.index_word[predicted_id] == '<end>':
            break
            
        result.append(tokenizer.index_word[predicted_id])
        dec_input = tf.expand_dims([predicted_id], 0)

    return ' '.join(result)

# --- USER INTERFACE ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Submit button
    if st.button("Generate Description", type="primary"):
        with st.spinner("Analyzing image..."):
            # Save the uploaded file temporarily so TensorFlow can read it
            temp_file_path = "temp_image.jpg"
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Generate the caption
            caption = evaluate(temp_file_path)
            
            # Display the result
            st.success(caption.capitalize())
            
            # Clean up the temporary file
            os.remove(temp_file_path)