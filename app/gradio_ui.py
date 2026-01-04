import gradio as gr
import numpy as np
import os
import soundfile as sf
from datetime import datetime

from app.audio_preprocessing import extract_features
from app.model_predict import predict_sleep_quality
from app.logic import sleep_recommendation, log_user_session


# ---------------- TIME HELPERS ----------------
def to_24h(hour, period):
    hour = int(hour)
    if period == "PM" and hour != 12:
        hour += 12
    if period == "AM" and hour == 12:
        hour = 0
    return float(hour)


def to_12h(h):
    h = int(round(h)) % 24
    if h == 0:
        return "12:00 AM"
    if h < 12:
        return f"{h}:00 AM"
    if h == 12:
        return "12:00 PM"
    return f"{h - 12}:00 PM"


# ---------------- MAIN APP ----------------
def run_app():

    def process_input(
        audio,
        bed_hour,
        bed_period,
        caffeine_mg,
        tiredness,
        last_sleep,
        age
    ):
        try:
            if audio is None:
                return "Please upload audio", "-", "-"

            sample_rate, audio_data = audio
            if audio_data.ndim == 2:
                audio_data = audio_data.mean(axis=1)

            os.makedirs("saved_audio", exist_ok=True)
            audio_path = os.path.join(
                "saved_audio",
                f"sleep_audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            )
            sf.write(audio_path, audio_data, sample_rate)

            features = extract_features(audio_path)

            input_vector = np.concatenate([
                features,
                [float(caffeine_mg), float(tiredness), float(last_sleep)]
            ])

            rf_score = float(predict_sleep_quality(input_vector))

            planned_bed_24 = to_24h(bed_hour, bed_period)

            bed_24, wake_24, final_score, label = sleep_recommendation(
                planned_bed_24,
                rf_score,
                age,
                last_sleep
            )

            log_user_session(
                log_path="data/user_logs.csv",
                caffeine_mg=caffeine_mg,
                tiredness=tiredness,
                previous_sleep_hrs=last_sleep,
                wake_time=wake_24,
                predicted_quality=final_score,
                age=age
            )

            return (
                f"{final_score:.2f} ({label})",
                to_12h(bed_24),
                to_12h(wake_24)
            )

        except Exception:
            return "Error", "-", "-"


    demo = gr.Interface(
        fn=process_input,
        inputs=[
            gr.Audio(label="Sleep Audio"),
            gr.Number(label="Planned Bedtime Hour (1–12)", minimum=1, maximum=12, precision=0),
            gr.Radio(["AM", "PM"], label="AM / PM"),
            gr.Number(label="Caffeine Intake (mg)"),
            gr.Slider(0, 10, step=1, label="Tiredness"),
            gr.Number(label="Hours Slept Last Night"),
            gr.Number(label="Age")
        ],
        outputs=[
            gr.Textbox(label="Sleep Quality"),
            gr.Textbox(label="Recommended Bedtime"),
            gr.Textbox(label="Recommended Wake-Up Time")
        ],
        title="ChronoSense MVP",
        description="Age-aware sleep analysis with healthy bedtime and wake-up recommendations.",
        css="""
        button[aria-label="Share"] {
            display: none !important;
        }
        """
    )

    demo.launch(share=False)
