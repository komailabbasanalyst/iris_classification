import streamlit as st
import pandas as pd

st.title("My First Streamlit APP")

st.write("Hello! This page was made with Python for Batch 06")

name = st.text_input("Enter your name")

if name:
    st.write(f"Hello, {name} how's your day going?")


age = st.slider("Select your age", 5, 18, 10)

st.write(f"{name}, Your age is {age}.")

language = ["Python","Java","C++","JavaScript"]

choice = st.selectbox("Choose a language",language)

st.write(f"{name}, your age is {age} and you Selected language is {choice}")

data = pd.DataFrame({
    "Day": [1,2,3,4,5],
    "Score" : [2,5,4,8,10]
})


st.dataframe(data)
st.line_chart(data.set_index("Day"))

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    uploaded_df = pd.read_csv(uploaded_file)
    st.dataframe(uploaded_df)