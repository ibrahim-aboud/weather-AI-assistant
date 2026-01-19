import pandas as pd
from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
import argparse
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--csvPath",
    type=str,
    default=r".\data\Algiers_Weather_Data.csv",
    help="Path to the CSV file"
)

parser.add_argument(
    "--prompt",
    type=str,
    default="give me the average temperature in the year 2022",
    help="Prompt string"
)


args = parser.parse_args()
csvPath, prompt = args.csvPath, args.prompt

def load_and_clean_data(file_path):
    
    df = pd.read_csv(file_path)
 
    # column_mapping = {
    #     'time': 'date',
    #     'weathercode (wmo code)': 'weather_code',
    #     'temperature_2m_max (°C)': 'max_temp_c',
    #     'temperature_2m_min (°C)': 'min_temp_c',
    #     'temperature_2m_mean (°C)': 'mean_temp_c',
    #     'apparent_temperature_max (°C)': 'max_apparent_temp_c',
    #     'apparent_temperature_min (°C)': 'min_apparent_temp_c',
    #     'apparent_temperature_mean (°C)': 'mean_apparent_temp_c',
    #     'sunrise (iso8601)': 'sunrise_time',
    #     'sunset (iso8601)': 'sunset_time',
    #     'precipitation_sum (mm)': 'precipitation_sum_mm',
    #     'rain_sum (mm)': 'rain_sum_mm',
    #     'snowfall_sum (cm)': 'snowfall_sum_cm',
    #     'precipitation_hours (h)': 'precip_duration_hours',
    #     'windspeed_10m_max (km/h)': 'max_windspeed_kmh',
    #     'windgusts_10m_max (km/h)': 'max_windgusts_kmh',
    #     'winddirection_10m_dominant (°)': 'wind_direction_deg',
    #     'shortwave_radiation_sum (MJ/m²)': 'radiation_sum_mj_m2',
    #     'et0_fao_evapotranspiration (mm)': 'evapotranspiration_mm'
    # }
    
    # df.rename(columns=column_mapping, inplace=True)

    # if 'date' in df.columns:
    #     df['date'] = pd.to_datetime(df['date'])
    
    # if 'sunrise_time' in df.columns:
    #     df['sunrise_time'] = pd.to_datetime(df['sunrise_time'])
    # if 'sunset_time' in df.columns:
    #     df['sunset_time'] = pd.to_datetime(df['sunset_time'])

    # df['rain_sum_mm'] = df['rain_sum_mm'].fillna(0)
    
    return df

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

def build_robust_agent(df, openrouter_key):
    llm = ChatOpenAI(
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1",
        model="xiaomi/mimo-v2-flash:free",
        temperature=0.0,
        model_kwargs={"stop": ["\nObservation:", "Observation:"]} 
    )

    prefix_instruction = """
    You are a Pandas DataFrame expert. 
    You have immediate access to a pandas dataframe named `df`.
    
    GUIDELINES:
    1. NEVER redefine `df`. Use the existing variable.
    2. Do NOT output "Final Answer" and "Action" in the same response.
    3. Action Input must be RAW Python code. Do not use markdown backticks (```).
    4. After you output an Action Input, STOP and wait for the Observation.
    
    FORMAT:
    Question: <question>
    Thought: <logic>
    Action: python_repl_ast
    Action Input: <python_code>
    """

    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,
        prefix=prefix_instruction,
        number_of_head_rows=3
    )

    return agent



load_dotenv(override=True)
api_key = os.getenv("MISTRAL_API_KEY")

my_key = api_key
df = load_and_clean_data(csvPath)
agent = build_robust_agent(df, my_key)

response = agent.invoke(prompt)
print(response["output"])

