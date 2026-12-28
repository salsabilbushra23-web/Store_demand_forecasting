
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from datetime import date

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Store Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("Store Item Demand Forecasting")
st.write(
    "Predict daily sales for a selected store and item "
    "using our trained XGBoost model."
)

# --------------------------------
# 2. Load Saved Model
# --------------------------------

@st.cache_resource
def load_model():
   import xgboost as xgb

   model = xgb.XGBRegressor()
   model.load_model("best_model.json")
   return model

try:
    model = load_model()
except Exception as e:
    st.error("Could not load best_model.json.")
    st.error(f"Error details: {e}")
    st.stop()

# --------------------------------
# 3. Model Features
# --------------------------------

features = [
    "store",
    "item",
    "year",
    "month",
    "day",
    "day_of_week"
]

ERROR_MARGIN = 18.413734054565438

# --------------------------------
# 4. User Inputs
# --------------------------------

st.header("Enter Prediction Details")

col1, col2 = st.columns(2)

with col1:
    store = st.selectbox(
        "Select Store",
        options=list(range(1, 11))
    )

with col2:
    item = st.selectbox(
        "Select Item",
        options=list(range(1, 51))
    )

date_range = st.date_input(
    "Select Date Range",
    value=(date(2017, 1, 1), date(2017, 1, 7)),
    min_value=date(2013, 1, 1),
    max_value=date(2017, 12, 31)
)

# --------------------------------
# 5. Generate Predictions
# --------------------------------

if st.button("Predict Sales", type="primary"):

    # Validate date range
    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.warning("Please select both a start date and an end date.")

    elif date_range[0] > date_range[1]:
        st.warning("End date must be after start date.")

    else:
        start_date, end_date = date_range

        # Generate daily dates
        dates = pd.date_range(
            start=start_date,
            end=end_date,
            freq="D"
        )

        # Create input data
        input_data = pd.DataFrame({
            "store": store,
            "item": item,
            "year": dates.year,
            "month": dates.month,
            "day": dates.day,
            "day_of_week": dates.dayofweek
        })

        # Keep exact training feature order
        input_data = input_data[features]

        # Make predictions
        predictions = np.maximum(
            model.predict(input_data),
            0
        )

        # --------------------------------
        # 6. Display Results
        # --------------------------------

        results = pd.DataFrame({
            "Date": dates,
            "Predicted Sales": predictions,
            "Lower Estimate": np.maximum(
                predictions - ERROR_MARGIN, 0
            ),
            "Upper Estimate": predictions + ERROR_MARGIN
        })

        st.subheader("Prediction Results")

        st.metric(
            "Total Predicted Sales",
            f"{predictions.sum():,.2f}"
        )

        st.metric(
            "Average Daily Predicted Sales",
            f"{predictions.mean():,.2f}"
        )

        st.write("Daily Sales Prediction Table")

        st.dataframe(
            results.round(2),
            use_container_width=True
        )

        # --------------------------------
        # 7. Prediction Chart
        # --------------------------------

        st.subheader("Daily Sales Forecast")

        chart_data = results.set_index("Date")[
            ["Predicted Sales", "Lower Estimate", "Upper Estimate"]
        ]

        st.line_chart(chart_data)

        # --------------------------------
        # 8. Error Range Explanation
        # --------------------------------

        st.subheader("Approximate Historical Error Range")

        st.write(
            "The model's 90th percentile absolute error "
            "on the test data was approximately 18.41 sales units."
        )

        st.info(
            "The lower and upper estimates show an approximate "
            "historical error margin. They are not guaranteed "
            "prediction intervals."
        )

        # --------------------------------
        # 9. Feature Importance
        # --------------------------------

        st.subheader("Feature Importance")

        if hasattr(model, "feature_importances_"):

            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=True
            )

            fig, ax = plt.subplots(figsize=(8, 5))

            ax.barh(
                importance_df["Feature"],
                importance_df["Importance"]
            )

            ax.set_xlabel("Importance")
            ax.set_ylabel("Feature")
            ax.set_title("XGBoost Feature Importance")

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        else:
            st.warning(
                "Feature importance is not available for this model."
            )

        st.success("Prediction completed successfully!")
