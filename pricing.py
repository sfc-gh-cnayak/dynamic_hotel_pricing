import streamlit as st
import pandas as pd

from snowflake.snowpark.context import get_active_session
from snowflake.ml.registry import Registry

st.title("Room Pricing Predictor")

session = get_active_session()
reg = Registry(session=session, database_name="HOTEL_PRICING_DB", schema_name="PUBLIC")
model = reg.get_model("ROOM_PRICING_MODEL")
mv = model.version("V1")

col1, col2 = st.columns(2)

with col1:
    room_type = st.selectbox("Room Type", [
        "Standard Double", "Standard King", "Deluxe Double", "Deluxe King",
        "Studio King", "Junior Suite", "Executive Suite", "Family Suite",
        "Penthouse", "Presidential Suite"
    ])
    bed_type = st.selectbox("Bed Type", ["King", "Queen", "Double", "Twin"])
    room_view = st.selectbox("Room View", ["City", "Ocean", "Garden", "Mountain", "Pool"])
    day_of_week = st.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    season = st.selectbox("Season", ["Spring", "Summer", "Fall", "Winter"])
    booking_channel = st.selectbox("Booking Channel", [
        "Direct", "OTA", "Corporate", "Travel Agent", "Loyalty", "Group"
    ])
    loyalty_tier = st.selectbox("Loyalty Tier", ["None", "Silver", "Gold", "Platinum", "Diamond"])
    local_event = st.selectbox("Local Event", [False, True])
    is_holiday = st.selectbox("Is Holiday", [False, True])

with col2:
    sqft = st.number_input("Square Feet", min_value=325, max_value=1500, value=500)
    max_occupancy = st.number_input("Max Occupancy", min_value=2, max_value=6, value=2)
    floor_num = st.number_input("Floor Number", min_value=1, max_value=30, value=5)
    length_of_stay = st.number_input("Length of Stay (nights)", min_value=1, max_value=7, value=2)
    num_guests = st.number_input("Number of Guests", min_value=1, max_value=6, value=2)
    lead_time_days = st.number_input("Lead Time (days)", min_value=0, max_value=180, value=14)
    occupancy_rate = st.slider("Occupancy Rate", min_value=0.30, max_value=1.00, value=0.75, step=0.01)

if st.button("Predict Nightly Rate", type="primary"):
    input_df = pd.DataFrame([{
        "ROOM_TYPE": room_type,
        "SQFT": sqft,
        "MAX_OCCUPANCY": max_occupancy,
        "BED_TYPE": bed_type,
        "ROOM_VIEW": room_view,
        "FLOOR_NUM": floor_num,
        "DAY_OF_WEEK": day_of_week,
        "SEASON": season,
        "LENGTH_OF_STAY": length_of_stay,
        "NUM_GUESTS": num_guests,
        "BOOKING_CHANNEL": booking_channel,
        "LOYALTY_TIER": loyalty_tier,
        "LEAD_TIME_DAYS": lead_time_days,
        "OCCUPANCY_RATE": occupancy_rate,
        "LOCAL_EVENT": int(local_event),
        "IS_HOLIDAY": int(is_holiday),
    }])
    with st.spinner("Running prediction..."):
        result = mv.run(input_df, function_name="PREDICT")
        prediction = result.iloc[0, -1]
    st.success(f"Predicted Nightly Rate: **${prediction:.2f}**")
