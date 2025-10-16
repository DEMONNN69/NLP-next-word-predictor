import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        font-size: 18px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    .prediction-box {
        background: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 20px 0;
    }
    .word-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        margin: 5px;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and tokenizer with caching
@st.cache_resource
def load_model_and_tokenizer():
    """Load the trained model and tokenizer"""
    try:
        # Custom object scope for loading the model with tf.nn.softmax
        import keras
        
        # Load model with custom objects
        with keras.saving.custom_object_scope({'softmax_v2': tf.nn.softmax}):
            model = tf.keras.models.load_model('model.h5', compile=False)
        
        # Recompile the model
        model.compile(
            loss='categorical_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )
        
        # Initialize and fit tokenizer
        tokenizer = Tokenizer()
        with open('./Sherlock Holmes.txt', 'r', encoding='utf-8') as f:
            data = f.read()
        tokenizer.fit_on_texts([data])
        
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

# Function to predict next words
def predict_next_words(model, tokenizer, text, num_words):
    """Generate next word predictions"""
    original_text = text
    predictions = []
    
    for i in range(num_words):
        try:
            # Tokenize and pad the text
            tok_text = tokenizer.texts_to_sequences([text])[0]
            pad_text = pad_sequences([tok_text], 17, padding='pre')
            
            # Get prediction
            pred = np.argmax(model.predict(pad_text, verbose=0))
            
            # Find the word corresponding to the prediction
            predicted_word = None
            for word, index in tokenizer.word_index.items():
                if index == pred:
                    predicted_word = word
                    break
            
            if predicted_word:
                predictions.append(predicted_word)
                text = text + " " + predicted_word
            else:
                break
        except Exception as e:
            st.warning(f"Prediction stopped at word {i+1}: {str(e)}")
            break
    
    return predictions, text

# Main app
def main():
    # Title and description
    st.title("🔮 Next Word Predictor")
    st.markdown("### Powered by Sherlock Holmes AI Model")
    
    # Load model and tokenizer
    with st.spinner("Loading model and tokenizer..."):
        model, tokenizer = load_model_and_tokenizer()
    
    if model is None or tokenizer is None:
        st.error("Failed to load model. Please check if 'model.h5' and 'Sherlock Holmes.txt' exist.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Info box
    st.info("💡 **Tip:** This model was trained on 'The Adventures of Sherlock Holmes'. Try phrases like: 'I wanted to tell him that', 'the mystery of the', or 'holmes said to'")
    
    # Input section
    st.markdown("---")
    st.subheader("📝 Enter Your Text")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        text_input = st.text_input(
            "Your text:",
            value="I wanted to tell him that",
            placeholder="Enter your text here...",
            label_visibility="collapsed"
        )
    
    with col2:
        num_words = st.number_input(
            "Words to predict:",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            label_visibility="collapsed"
        )
    
    # Display number of words info
    st.caption(f"Will predict {num_words} word(s)")
    
    # Predict button
    if st.button("🚀 Predict Next Words", use_container_width=True):
        if not text_input.strip():
            st.warning("⚠️ Please enter some text!")
        else:
            # Show progress
            with st.spinner("🤖 AI is thinking..."):
                predictions, full_text = predict_next_words(
                    model, tokenizer, text_input, num_words
                )
            
            if predictions:
                # Display results
                st.markdown("---")
                st.subheader("📊 Prediction Results")
                
                # Original text
                st.markdown("**Original Text:**")
                st.markdown(f'<div class="prediction-box">{text_input}</div>', unsafe_allow_html=True)
                
                # Predicted words as badges
                st.markdown("**Predicted Words:**")
                words_html = ""
                for i, word in enumerate(predictions, 1):
                    words_html += f'<span class="word-badge">{i}. {word}</span> '
                st.markdown(f'<div style="padding: 10px 0;">{words_html}</div>', unsafe_allow_html=True)
                
                # Full text
                st.markdown("**Complete Generated Text:**")
                st.success(full_text)
                
                # Download option
                st.download_button(
                    label="📥 Download Result",
                    data=f"Original: {text_input}\n\nPredicted Words: {', '.join(predictions)}\n\nFull Text: {full_text}",
                    file_name="prediction_result.txt",
                    mime="text/plain"
                )
            else:
                st.warning("⚠️ No predictions could be generated. Try different input text.")
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This Next Word Predictor uses an LSTM neural network trained on 
        "The Adventures of Sherlock Holmes" by Arthur Conan Doyle.
        """)
        
        st.header("🎯 Model Details")
        st.write("""
        - **Architecture:** LSTM
        - **Embedding Dim:** 17
        - **LSTM Units:** 200
        - **Sequence Length:** 17
        - **Training Corpus:** Sherlock Holmes
        """)
        
        st.header("📚 Example Prompts")
        example_prompts = [
            "I wanted to tell him that",
            "the mystery of the",
            "holmes said to",
            "to discover what is wanted by",
            "it was a dark and"
        ]
        
        for prompt in example_prompts:
            if st.button(f"Try: {prompt}", key=prompt):
                st.session_state['text_input'] = prompt
                st.rerun()
        
        st.markdown("---")
        st.markdown("Made with ❤️ using Streamlit")

if __name__ == "__main__":
    main()
