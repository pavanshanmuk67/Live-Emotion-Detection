import streamlit as st
from deepface import DeepFace
import cv2
import numpy as np

st.title("Moodify: Accurate Facial Emotion Detection with DeepFace")

# Button to capture and detect emotion
if st.button("Capture and Detect Emotion"):
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if ret:
        try:
            # Analyze with DeepFace
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

            # Handle list output if necessary
            if isinstance(result, list):
                result = result[0]

            dominant_emotion = result['dominant_emotion']
            emotion_scores = result['emotion']
            face = result.get("region")

            if face:
                x, y, w, h = face['x'], face['y'], face['w'], face['h']
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, dominant_emotion, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                st.warning("Face not clearly detected, please ensure your face is visible and well-lit.")

            # Convert BGR to RGB for Streamlit display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Display in Streamlit
            st.image(frame_rgb, caption="Captured Frame with Detected Emotion", use_container_width=True)
            st.write(f"Detected Emotion: **{dominant_emotion.capitalize()}**")
            st.write("Emotion Scores:", emotion_scores)

        except Exception as e:
            st.error(f"Error during emotion detection: {e}")

    else:
        st.error("Failed to capture from webcam. Please ensure your camera is accessible.")
