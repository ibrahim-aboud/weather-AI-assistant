import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend
import matplotlib.pyplot as plt
from pandasai import SmartDataframe
#from pandasai.llm import OpenAI # Use this for OpenRouter
from pandasai_openai import OpenAI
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
    default="Bar Chart of the Average temperature of each month across all months for the year 2010",
    help="Prompt string"
)


args = parser.parse_args()
csvPath, prompt = args.csvPath, args.prompt

# ---------------------------------------------------------
# 1. Create / load dataframe
# ---------------------------------------------------------
df = pd.read_csv(csvPath)

# =========================================================
# 1. DEFINE CUSTOM OPENROUTER CLASS (The Fix)
# =========================================================
class OpenRouter(OpenAI):
    def __init__(self, api_token, api_base, model, temperature=0):
        # 1. "Bait": Initialize with a standard OpenAI model to pass the check
        super().__init__(
            api_token=api_token,
            api_base=api_base,
            model="gpt-3.5-turbo", # Dummy valid model
            temperature=temperature
        )
        # 2. "Switch": Force the actual OpenRouter model name
        self.model = model

# ---------------------------------------------------------
# 2. Configure OpenRouter (Xiaomi MiMo-V2-Flash)
# ---------------------------------------------------------
# Replace "YOUR_OPENROUTER_KEY" with your actual key string

from dotenv import load_dotenv
import os


load_dotenv(override=True)
api_key = os.getenv("API_KEY")


llm = OpenRouter(
    api_token=api_key, 
    api_base="https://openrouter.ai/api/v1",
    model="xiaomi/mimo-v2-flash:free", # The exact ID for the free version
)

# ---------------------------------------------------------
# 3. Wrap dataframe with PandasAI
# ---------------------------------------------------------
df_ai = SmartDataframe(
    df,
    config={
        "llm": llm,
        "verbose":  False,
        "save_charts": False,
        "open_charts": False,
        "save_charts_path": ".\charts"
    }
)

# ---------------------------------------------------------
# 4. Natural language → plot
# ---------------------------------------------------------

response = df_ai.chat(f"""

Given a pandas DataFrame with columns representing different variables: {df.columns.tolist()}

{prompt}

""")

# print("\n--- Output ---")
if response : 
    print("Image Generated successfully")


#for some reason the bellow code does not work "must have verbose= "True" instead

# # Debug: Print the code to see what the model actually wrote
# print("\n--- Generated Code ---")
# print(df_ai.last_code_generated)