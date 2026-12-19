#!/usr/bin/env python
# coding: utf-8

# In[16]:


import joblib
import numpy as np
import pandas as pd
import streamlit as st


# In[17]:


# 1. Page Configuration
st.set_page_config(
    page_title="Ames House Price Predictor",
    page_icon="🏠",
    layout="centered",
)


# In[18]:


# 2. Load the saved model pipeline & metadata once
@st.cache_resource
def load_artifact():
    return joblib.load("ames_model.pkl")


artifact = load_artifact()
pipeline = artifact["pipeline"]
neighborhoods = artifact["neighborhoods"]


# In[19]:


# Human-readable labels mapped to dataset ordinal codes
KITCHEN_MAP = {
    "Excellent (Ex)": "Ex",
    "Good (Gd)": "Gd",
    "Typical / Average (TA)": "TA",
    "Fair (Fa)": "Fa",
    "Poor (Po)": "Po",
}


# In[20]:


# 3. Header
st.title("🏠 Ames Housing Price Predictor")
st.write(
    "Adjust the 7 property features below and click **Predict Price** to estimate market value."
)


# In[21]:


# 4. Input Form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        overall_qual = st.slider(
            "Overall Material & Finish Quality (1–10)",
            min_value=1,
            max_value=10,
            value=6,
            help="1 = Very Poor, 5 = Average, 10 = Very Excellent",
        )

        total_sf = st.number_input(
            "Total Living + Basement Area (sq ft)",
            min_value=500,
            max_value=8000,
            value=2500,
            step=50,
            help="Combined above-ground living area and total basement sq ft",
        )

        year_built = st.slider(
            "Year Built",
            min_value=1872,
            max_value=2010,
            value=1995,
        )

        neighborhood = st.selectbox(
            "Neighborhood (Ames, IA)",
            options=neighborhoods,
            index=neighborhoods.index("NAmes") if "NAmes" in neighborhoods else 0,
        )

    with col2:
        garage_cars = st.selectbox(
            "Garage Capacity (Cars)",
            options=[0, 1, 2, 3, 4],
            index=2,
        )

        full_bath = st.selectbox(
            "Full Bathrooms Above Ground",
            options=[0, 1, 2, 3, 4],
            index=2,
        )

        kitchen_label = st.selectbox(
            "Kitchen Quality",
            options=list(KITCHEN_MAP.keys()),
            index=1,  # Defaults to Good (Gd)
        )

    submitted = st.form_submit_button(
        "Predict Price", type="primary", use_container_width=True
    )


# In[25]:


# 5. Prediction Logic
if submitted:
    # Build a 1-row DataFrame matching the exact column names used during training
    input_df = pd.DataFrame(
        [
            {
                "OverallQual": overall_qual,
                "TotalSF": float(total_sf),
                "GarageCars": float(garage_cars),
                "FullBath": full_bath,
                "YearBuilt": year_built,
                "Neighborhood": neighborhood,
                "KitchenQual": KITCHEN_MAP[kitchen_label],
            }
        ]
    )
    # Predict log price and convert back to USD
    pred_log = pipeline.predict(input_df)[0]
    pred_price = np.expm1(pred_log)

    st.divider()
    st.metric(label="Estimated Sale Price", value=f"${pred_price:,.0f}")
    st.caption(
        f"Price per total sq ft: **${pred_price / total_sf:,.2f} / sq ft** · "
        f"Neighborhood: **{neighborhood}**"
    )


# In[ ]:




