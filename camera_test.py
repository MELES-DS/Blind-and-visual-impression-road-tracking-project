import streamlit as st
from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Camera Test")
st.title("Live Camera Test")
st.write("Press Start and allow this browser to use its camera.")

webrtc_streamer(
    key="camera-test",
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    media_stream_constraints={"video": True, "audio": False},
)
