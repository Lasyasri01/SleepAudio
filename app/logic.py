import pandas as pd
from datetime import datetime
import os


# -------------------------------------------------
# USER SESSION LOGGING (UNCHANGED)
# -------------------------------------------------
def log_user_session(
    log_path,
    caffeine_mg,
    tiredness,
    previous_sleep_hrs,
    wake_time,
    predicted_quality,
    age=None
):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    new_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "caffeine_mg": caffeine_mg,
        "tiredness": tiredness,
        "previous_sleep_hrs": previous_sleep_hrs,
        "wake_time": wake_time,
        "sleep_quality": predicted_quality,
        "age": age
    }

    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
    else:
        df = pd.DataFrame([new_entry])

    df.to_csv(log_path, index=False)


# -------------------------------------------------
# REQUIRED SLEEP HOURS BY AGE
# -------------------------------------------------
def required_sleep_by_age(age):
    if age < 1:
        return 13
    elif age <= 2:
        return 12
    elif age <= 12:
        return 10
    elif age <= 17:
        return 9
    elif age <= 64:
        return 8
    else:
        return 7


# -------------------------------------------------
# HEALTHY BEDTIME BY AGE (24H INTERNAL)
# -------------------------------------------------
def healthy_bedtime_by_age(age):
    if age < 1:
        return 20.0     # 8:00 PM
    elif age <= 2:
        return 20.5     # 8:30 PM
    elif age <= 12:
        return 21.0     # 9:00 PM
    elif age <= 17:
        return 22.0     # 10:00 PM
    elif age <= 64:
        return 22.5     # 10:30 PM
    else:
        return 21.5     # 9:30 PM


# -------------------------------------------------
# MAIN SLEEP RECOMMENDATION LOGIC
# -------------------------------------------------
def sleep_recommendation(
    planned_bedtime_24,
    rf_quality_score,
    age,
    hours_slept_last_night
):
    # ----- Required sleep -----
    required_sleep = required_sleep_by_age(age)

    # ----- Sleep debt -----
    sleep_debt = required_sleep - hours_slept_last_night
    if sleep_debt >= 2:
        required_sleep += 1

    # ----- Healthy bedtime -----
    system_bedtime = healthy_bedtime_by_age(age)

    # ----- Late night override -----
    # Any AM bedtime (0–5.99) is unhealthy
    if planned_bedtime_24 < 6:
        recommended_bedtime = system_bedtime
    else:
        recommended_bedtime = system_bedtime

        # Allow clearly early sleepers
        if planned_bedtime_24 >= 18 and planned_bedtime_24 < system_bedtime:
            recommended_bedtime = planned_bedtime_24

    # ----- Wake-up time calculation -----
    recommended_wakeup = recommended_bedtime + required_sleep
    if recommended_wakeup >= 24:
        recommended_wakeup -= 24

    # ----- Sleep quality adjustment -----
    final_quality = rf_quality_score

    if hours_slept_last_night < 4:
        final_quality -= 2
    elif hours_slept_last_night < 6:
        final_quality -= 1
    elif hours_slept_last_night >= required_sleep:
        final_quality += 0.5

    final_quality = max(0, min(10, final_quality))

    # ----- Label -----
    if final_quality < 4:
        label = "Poor Sleep"
    elif final_quality < 7:
        label = "Average Sleep"
    else:
        label = "Good Sleep"

    return (
        round(recommended_bedtime, 2),
        round(recommended_wakeup, 2),
        round(final_quality, 2),
        label
    )
