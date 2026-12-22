import streamlit as st
import numpy as np
import pickle
import os
from PIL import Image, ImageOps
from google import genai
from google.genai import types

# Set page config
st.set_page_config(page_title="Digit Recognition App", page_icon="🔢", layout="centered")

# Custom CSS for better styling
st.markdown("""
<style>
    .hero {
        text-align: center;
        padding: 2rem 1rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero h1 { color: white; font-size: 2.4rem; margin: 0; padding: 0; }
    .hero p { color: #cfe8ef; margin: 0.5rem 0 0 0; }
    .result-box {
        padding: 1.5rem;
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        border-radius: 20px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 24px rgba(17, 153, 142, 0.35);
    }
    .digit { font-size: 7rem; font-weight: 800; line-height: 1.1; }
</style>
""", unsafe_allow_html=True)


def get_default_api_key():
    """Safely fetch GEMINI_API_KEY from Streamlit secrets or environment variables"""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


# Cache the model loading
@st.cache_resource
def load_model():
    """Load the trained digit classification model"""
    model_path = 'cnn.pkl'
    try:
        with open(model_path, 'rb') as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error(f"❌ Model file '{model_path}' not found. Please ensure the file exists.")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
    return None


def is_handwritten_digit(uploaded_file, api_key):
    """Use Gemini AI to verify whether the image contains a single handwritten digit"""
    try:
        client = genai.Client(api_key=api_key)
        mime_type = uploaded_file.type or "image/jpeg"

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=uploaded_file.getvalue(), mime_type=mime_type),
                (
                    "Does this image show exactly one handwritten or printed digit from 0 to 9? "
                    "Reply with ONLY 'YES' or 'NO'. If it shows several digits, letters, "
                    "a normal photo or a document, reply 'NO'."
                )
            ]
        )
        return response.text.strip().upper().startswith("YES"), None
    except Exception as e:
        return False, str(e)


def preprocess_image(uploaded_file, input_shape, transpose=False):
    """Make a white-on-black digit, then match the model's input shape"""
    uploaded_file.seek(0)
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img)          # fix rotation of phone photos

    # Transparent PNG: paste on white, otherwise the background turns black
    img = img.convert('RGBA')
    white = Image.new('RGBA', img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(white, img).convert('L')   # grayscale

    arr = np.array(img, dtype='float32')

    # If the border is bright, the background is white, so invert
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if np.median(border) > 127:
        arr = 255 - arr
        border = 255 - border

    # Remove background noise and shadows
    arr = np.clip(arr - np.median(border), 0, None)
    if arr.max() < 30:                          # blank image
        return None, None
    arr[arr < 0.25 * arr.max()] = 0
    arr = arr / arr.max() * 255

    # Crop around the digit, resize to fit 24x24, then center on a 28x28 canvas
    rows, cols = np.nonzero(arr)
    crop = arr[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    digit = Image.fromarray(crop.astype('uint8'))
    scale = 24 / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    canvas = Image.new('L', (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

    pixels = np.array(canvas, dtype='float32') / 255.0      # scale to 0-1
    if transpose:                               # for models trained on raw EMNIST
        pixels = pixels.T

    # Match the model's input shape: (None, height, width, channels)
    _, height, width, channels = input_shape
    resized = Image.fromarray((pixels * 255).astype('uint8')).resize((width, height))
    pixels = np.array(resized, dtype='float32') / 255.0
    pixels = np.stack([pixels] * channels, axis=-1)     # repeat gray into each channel

    return np.expand_dims(pixels, axis=0), canvas


def predict_digit(processed_image, classifier):
    """Return (digit, confidence). Confidence is None if the model gives only the digit"""
    result = np.asarray(classifier.predict(processed_image))

    if result.size == 10:                       # 10 probabilities
        return int(np.argmax(result)), float(np.max(result) * 100)

    return int(result.ravel()[0]), None         # direct integer digit


def main():
    """Main Streamlit app"""

    default_key = get_default_api_key()
    with st.sidebar:
        st.header("⚙️ Settings")
        use_gemini = st.toggle("Verify image with Gemini", value=bool(default_key))
        api_key = default_key
        if use_gemini:
            if default_key:
                st.success("✅ Gemini API Key loaded from secrets.")
            else:
                api_key = st.text_input("Gemini API Key", type="password")
        transpose = st.toggle(
            "Transpose input",
            help="Turn ON if predictions are wrong and you trained on raw EMNIST without transposing."
        )

    st.markdown("""
    <div class="hero">
        <h1>🔢 Handwritten Digit Recognizer</h1>
        <p>CNN trained on EMNIST &bull; Predicts digits 0 to 9</p>
    </div>
    """, unsafe_allow_html=True)

    classifier = load_model()

    with st.expander("📋 Instructions"):
        st.write("""
- Write **one** digit (0-9) with a dark pen on plain white paper.
- Upload the image or take a photo with your camera.
- The app resizes it to the CNN's input shape and predicts the digit.
        """)

    upload_tab, camera_tab = st.tabs(["📁 Upload Image", "📷 Use Camera"])
    with upload_tab:
        uploaded = st.file_uploader("Choose a digit image", type=['png', 'jpg', 'jpeg', 'jfif'])
    with camera_tab:
        # The camera starts only when the user asks for it
        photo = st.camera_input("Take a photo") if st.toggle("Turn on camera") else None

    source = photo or uploaded                  # camera photo gets priority

    if source is not None:
        col1, col2 = st.columns(2)
        col1.image(source, caption="Your Image", width="stretch")
        input_shape = getattr(classifier, 'input_shape', (None, 28, 28, 3))
        processed, preview = preprocess_image(source, input_shape, transpose)

        if processed is None:
            st.warning("⚠️ No digit found. Please use an image with clear contrast.")
            st.stop()

        col2.image(preview.resize((280, 280), Image.NEAREST),
                   caption="Processed digit", width="stretch")

        if st.button("🚀 Predict Digit", type="primary", width="stretch"):
            if classifier is None:
                st.error("❌ Model not available. Please check if 'cnn.pkl' exists.")
                st.stop()

            # Step 1: Gatekeeper check with Gemini AI
            if use_gemini:
                if not api_key:
                    st.warning("⚠️ Enter your Gemini API Key or turn off verification.")
                    st.stop()
                with st.spinner("🔍 Verifying the image..."):
                    valid, error_msg = is_handwritten_digit(source, api_key)
                if error_msg:
                    st.error(f"❌ Gemini API Error: {error_msg}")
                    st.stop()
                if not valid:
                    st.error("🚫 Please upload an image of a single digit (0-9).")
                    st.stop()

            # Step 2: Run the CNN
            try:
                with st.spinner("🔄 Recognizing..."):
                    digit, confidence = predict_digit(processed, classifier)
            except Exception as e:
                st.error(f"❌ Error making prediction: {e}")
                st.stop()

            st.markdown(f"""
            <div class="result-box">
                <div>Predicted Digit</div>
                <div class="digit">{digit}</div>
            </div>
            """, unsafe_allow_html=True)

            if confidence is not None:
                st.progress(min(confidence / 100, 1.0), text=f"Confidence: {confidence:.1f}%")

    st.markdown("---")
    st.caption("Built with ❤️ using Streamlit, CNN & Gemini AI")


if __name__ == "__main__":
    main()