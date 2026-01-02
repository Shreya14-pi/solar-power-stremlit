
import streamlit as st
import joblib
import pandas as pd

# Load the model and scaler
model = joblib.load('solar_power_xgboost_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title('Solar Power Generation Prediction')
st.write('Enter the environmental conditions to predict solar power generation.')

# Input features
distance_to_solar_noon = st.slider('Distance to Solar Noon', 0.0, 1.2, 0.5)
temperature = st.slider('Temperature (Fahrenheit)', 30, 90, 60)
wind_direction = st.slider('Wind Direction (degrees)', 0, 360, 180)
wind_speed = st.slider('Wind Speed (mph)', 0.0, 30.0, 10.0)
sky_cover = st.slider('Sky Cover (0-4)', 0, 4, 2)
visibility = st.slider('Visibility (miles)', 0.0, 10.0, 10.0)
humidity = st.slider('Humidity (%)', 0, 100, 70)
average_wind_speed_period = st.slider('Average Wind Speed (period) (mph)', 0.0, 40.0, 10.0)
average_pressure_period = st.slider('Average Pressure (period) (inHg)', 29.0, 31.0, 30.0)

# Create a DataFrame for the input
input_data = pd.DataFrame([[distance_to_solar_noon, temperature, wind_direction, wind_speed,
                            sky_cover, visibility, humidity, average_wind_speed_period,
                            average_pressure_period]],
                          columns=['distance-to-solar-noon', 'temperature', 'wind-direction', 'wind-speed',
                                   'sky-cover', 'visibility', 'humidity', 'average-wind-speed-(period)',
                                   'average-pressure-(period)'])

# Scale the input data
scaled_input_data = scaler.transform(input_data)

# Predict power generation
if st.button('Predict Power Generated'):
    prediction = model.predict(scaled_input_data)
    st.success(f'Predicted Power Generated: {prediction[0]:.2f} units')
