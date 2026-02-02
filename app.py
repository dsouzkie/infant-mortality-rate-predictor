import pandas as pd
import numpy as np
from prophet import Prophet
import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output
import plotly.express as px
import os


# --- Data Loading and Forecasting Functions ---

def load_and_merge_data(file_path):
    """
    Load and merge the Infant Mortality Rate (IMR), Fertility, Education, and Nutrition data from the Excel file.
    Expected sheets:
      - "inf 2011---2018" for IMR data
      - "fertility" for Fertility data
      - "education" for Education data
      - "nutrition" for Nutrition data
    Returns a merged DataFrame in long format.
    """
    # Load sheets
    df_im = pd.read_excel(file_path, sheet_name="inf 2011---2018")
    df_fert = pd.read_excel(file_path, sheet_name="fertility")
    df_edu = pd.read_excel(file_path, sheet_name="education")
    df_nut = pd.read_excel(file_path, sheet_name="nutrition")
    
    # Drop serial number columns if present
    for df in [df_im, df_fert, df_edu, df_nut]:
        if "S. N." in df.columns:
            df.drop(columns=["S. N."], inplace=True)
    
    # Reshape from wide to long format
    df_im_long = df_im.melt(id_vars=["State/UT"], var_name="Year", value_name="Infant Mortality Rate")
    df_fert_long = df_fert.melt(id_vars=["State/UT"], var_name="Year", value_name="Fertility")
    df_edu_long = df_edu.melt(id_vars=["State/UT"], var_name="Year", value_name="Education")
    df_nut_long = df_nut.melt(id_vars=["State/UT"], var_name="Year", value_name="Nutrition")
    
    # Convert Year to numeric
    for df in [df_im_long, df_fert_long, df_edu_long, df_nut_long]:
        df["Year"] = pd.to_numeric(df["Year"])
    
    # Merge all data on State/UT and Year; drop rows with missing values
    df_merged = pd.merge(df_im_long, df_fert_long, on=["State/UT", "Year"], how="inner")
    df_merged = pd.merge(df_merged, df_edu_long, on=["State/UT", "Year"], how="inner")
    df_merged = pd.merge(df_merged, df_nut_long, on=["State/UT", "Year"], how="inner")
    df_merged = df_merged.dropna()
    return df_merged

def forecast_imr_prophet_with_regressors(df_merged, state, forecast_period=10):
    """
    Forecast IMR using Prophet with Fertility, Education, and Nutrition as extra regressors.
    Instead of a simple log transformation, this function uses log1p/expm1 to better preserve scale.
    It also filters out historical data from the forecast so that years are not repeated.
    """
    df_state = df_merged[df_merged["State/UT"] == state].copy()
    df_state['ds'] = pd.to_datetime(df_state['Year'].astype(int).astype(str) + "-01-01")
    df_state.rename(columns={'Infant Mortality Rate': 'y'}, inplace=True)
    
    # Use log1p so that transformation is more stable for low values.
    df_state['y'] = np.log1p(df_state['y'].replace(0, 1e-5))
    
    # Set up Prophet model with extra regressors
    model = Prophet(yearly_seasonality=False, changepoint_prior_scale=0.5)
    model.add_regressor('Fertility')
    model.add_regressor('Education')
    model.add_regressor('Nutrition')
    
    # Fit the model
    model.fit(df_state[['ds', 'y', 'Fertility', 'Education', 'Nutrition']])
    
    # Create future dataframe
    future = model.make_future_dataframe(periods=forecast_period, freq='Y')
    last_fertility = df_state['Fertility'].iloc[-1]
    last_education = df_state['Education'].iloc[-1]
    last_nutrition = df_state['Nutrition'].iloc[-1]
    future['Fertility'] = last_fertility
    future['Education'] = last_education
    future['Nutrition'] = last_nutrition
    
    forecast = model.predict(future)
    
    # Filter out historical dates
    last_date = df_state['ds'].max()
    forecast = forecast[forecast['ds'] > last_date].copy()
    
    # Revert the transformation using expm1 (inverse of log1p)
    forecast['yhat'] = np.expm1(forecast['yhat'])
    
    return forecast, model

def forecast_all_states(df_merged, forecast_period=10):
    """
    Forecast IMR for each state using the above function.
    Returns a dictionary with state names as keys and forecast DataFrames.
    """
    states = df_merged["State/UT"].unique()
    forecasts = {}
    for state in states:
        forecast, _ = forecast_imr_prophet_with_regressors(df_merged, state, forecast_period)
        forecast['Year'] = forecast['ds'].dt.year
        forecasts[state] = forecast[['Year', 'yhat']]
    return forecasts

# --- NEW: Forecasting Each Parameter (Fertility, Education, Nutrition) Separately ---

def forecast_parameter(df_merged, state, parameter, forecast_period=10):
    """
    Forecast a single parameter (Fertility, Education, or Nutrition) using Prophet.
    Returns future predictions (only future years, no duplicates).
    """
    df_state = df_merged[df_merged["State/UT"] == state].copy()
    df_state['ds'] = pd.to_datetime(df_state['Year'].astype(int).astype(str) + "-01-01")
    df_state.rename(columns={parameter: 'y'}, inplace=True)
    
    model = Prophet(yearly_seasonality=False, changepoint_prior_scale=0.5)
    model.fit(df_state[['ds', 'y']])
    
    future = model.make_future_dataframe(periods=forecast_period, freq='Y')
    forecast = model.predict(future)
    
    # Filter out historical dates
    last_date = df_state['ds'].max()
    forecast = forecast[forecast['ds'] > last_date].copy()
    
    # Rename yhat column for clarity and add Year column
    forecast.rename(columns={'yhat': f'yhat_{parameter}'}, inplace=True)
    forecast['Year'] = forecast['ds'].dt.year
    return forecast[['Year', f'yhat_{parameter}']]

def forecast_all_parameters(df_merged, state, forecast_period=10):
    """
    Forecast Fertility, Education, and Nutrition for a given state over future years.
    Merges the three forecasts and computes a recommendation based on the worst (lowest relative performance) parameter each year.
    
    Because the scales differ (Fertility in per 1000 women, Education & Nutrition in percentages):
      - For Fertility, lower values are desirable. Its normalized value is inverted.
      - For Education and Nutrition, higher percentages are desirable.
    
    The recommendation is based on the normalized scores (0-1 scale) computed over the forecast period.
    """
    fert_forecast = forecast_parameter(df_merged, state, 'Fertility', forecast_period)
    edu_forecast = forecast_parameter(df_merged, state, 'Education', forecast_period)
    nut_forecast = forecast_parameter(df_merged, state, 'Nutrition', forecast_period)
    
    # Merge forecasts on Year
    df_params = fert_forecast.merge(edu_forecast, on='Year').merge(nut_forecast, on='Year')
    
    # Round the forecasted values for display
    df_params['yhat_Fertility'] = df_params['yhat_Fertility'].round(2)
    df_params['yhat_Education'] = df_params['yhat_Education'].round(2)
    df_params['yhat_Nutrition'] = df_params['yhat_Nutrition'].round(2)
    
    # Normalize each parameter over the forecast period
    # For Fertility: lower is better => invert the normalized score.
    fert_min = df_params['yhat_Fertility'].min()
    fert_max = df_params['yhat_Fertility'].max()
    if fert_max - fert_min != 0:
        df_params['norm_fert'] = 1 - (df_params['yhat_Fertility'] - fert_min) / (fert_max - fert_min)
    else:
        df_params['norm_fert'] = 0.5
        
    # For Education (higher is better)
    edu_min = df_params['yhat_Education'].min()
    edu_max = df_params['yhat_Education'].max()
    if edu_max - edu_min != 0:
        df_params['norm_edu'] = (df_params['yhat_Education'] - edu_min) / (edu_max - edu_min)
    else:
        df_params['norm_edu'] = 0.5
        
    # For Nutrition (higher is better)
    nut_min = df_params['yhat_Nutrition'].min()
    nut_max = df_params['yhat_Nutrition'].max()
    if nut_max - nut_min != 0:
        df_params['norm_nut'] = (df_params['yhat_Nutrition'] - nut_min) / (nut_max - nut_min)
    else:
        df_params['norm_nut'] = 0.5
        
    # For each year, choose the parameter with the lowest normalized score (worst performance)
    def recommendation(row):
        norm_values = {
            'Fertility': row['norm_fert'],
            'Education': row['norm_edu'],
            'Nutrition': row['norm_nut']
        }
        worst = min(norm_values, key=norm_values.get)
        if worst == 'Fertility':
            return 'Enhance fertility control measures'
        elif worst == 'Education':
            return 'Increase education initiatives'
        elif worst == 'Nutrition':
            return 'Boost nutritional support programs'
        else:
            return 'Balanced: maintain current efforts'
    
    df_params['Recommendation'] = df_params.apply(recommendation, axis=1)
    # Optionally drop normalized columns from final output
    df_params.drop(columns=['norm_fert','norm_edu','norm_nut'], inplace=True)
    
    return df_params

# --- Load Data & Compute Forecasts ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "data", "DDG.xlsx")
 # Update file path as needed
df_merged = load_and_merge_data(file_path)
forecasts_imr = forecast_all_states(df_merged, forecast_period=10)

# --- Dash Application ---
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("10-Year IMR Forecasts (Prophet with Fertility, Education, and Nutrition)"),
    
    html.Label("Select State/UT:"),
    dcc.Dropdown(
        id='state-dropdown',
        options=[{'label': state, 'value': state} for state in forecasts_imr.keys()],
        value=list(forecasts_imr.keys())[0]
    ),
    
    # IMR Forecast Graphs
    dcc.Graph(id='forecast-graph'),
    dcc.Graph(id='forecast-bar-chart'),
    
    html.H2("IMR Forecast Data Table"),
    dash_table.DataTable(
        id='forecast-table',
        columns=[
            {"name": "Year", "id": "Year"},
            {"name": "Predicted IMR", "id": "yhat", "type": "numeric", "format": {"specifier": ".2f"}}
        ],
        data=[],
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center'}
    ),
    
    html.H2("Forecasted Parameters & Preventive Measures"),
    dash_table.DataTable(
        id='parameters-table',
        columns=[
            {"name": "Year", "id": "Year"},
            {"name": "Fertility", "id": "yhat_Fertility", "type": "numeric", "format": {"specifier": ".2f"}},
            {"name": "Education", "id": "yhat_Education", "type": "numeric", "format": {"specifier": ".2f"}},
            {"name": "Nutrition", "id": "yhat_Nutrition", "type": "numeric", "format": {"specifier": ".2f"}},
            {"name": "Recommendation", "id": "Recommendation"}
        ],
        data=[],
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center'}
    )
])

@app.callback(
    [Output('forecast-graph', 'figure'),
     Output('forecast-bar-chart', 'figure'),
     Output('forecast-table', 'data'),
     Output('parameters-table', 'data')],
    [Input('state-dropdown', 'value')]
)
def update_output(selected_state):
    # --- IMR Forecast Data ---
    df_forecast_imr = forecasts_imr[selected_state]
    
    # Line Chart (IMR)
    fig_line = px.line(df_forecast_imr, x="Year", y="yhat", markers=True,
                       title=f"IMR Forecast for {selected_state}",
                       labels={"yhat": "Predicted IMR"})
    
    # Bar Chart (IMR)
    fig_bar = px.bar(df_forecast_imr, x="Year", y="yhat",
                     title=f"IMR Forecast (Bar Chart) - {selected_state}",
                     labels={"yhat": "Predicted IMR"},
                     color="yhat", color_continuous_scale="Blues")
    
    # --- Parameter Forecasts & Recommendations ---
    df_params = forecast_all_parameters(df_merged, selected_state, forecast_period=10)
    
    return (
        fig_line,
        fig_bar,
        df_forecast_imr.to_dict('records'),
        df_params.to_dict('records')
    )

if __name__ == '__main__':
    app.run_server(debug=True, port=8061) 