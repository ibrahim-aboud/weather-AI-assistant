# Weather AI Assistant 🌤️

A multi-agent weather assistant built with **LangChain** / **LangGraph**. All agents are orchestrated by an orchestrator llm agent. The orchestrator coordinates specialized sub-agents and deterministic tools to answer weather questions, run forecasts, and generate full PDF reports with charts and tables — all through a Streamlit chat interface.

## Architecture

```
                        ┌─────────────────────┐
                        │   Streamlit UI       │
                        │      (app.py)        │
                        └──────────┬───────────┘
                                   │
                        ┌──────────▼───────────┐
                        │  Orchestrator Agent   │
                        │  (ChatMistralAI,      │
                        │   main.py)            │
                        └──────────┬───────────┘
                                   │
   ┌────────────┬─────────────────┼─────────────────┬─────────────────┐
   ▼             ▼                 ▼                 ▼                 ▼
predict_weather draw_chart    call_csv_expert     seeChart      report_generator
_day/_interval  (Drawer.py,   (ExpertCSV.py,      (gpt-4.1-mini  (sub-agent:
(RandomForest    pandasai +   langchain_          vision, via    structure →
model, .joblib)  OpenRouter   experimental pandas  init_chat_    content → PDF,
                 free model)  agent, OpenRouter)   model)         ChatMistralAI)
```

- **Orchestrator agent** (`create_weather_agent`, `main.py`) — the main LLM loop, backed by `ChatMistralAI`, holding all top-level tools and persistent conversation memory (`InMemorySaver`). System prompt = `base.txt` + `RULES.txt` concatenated.
- **Weather prediction** (`predict_weather_day`, `predict_weather_interval`) — loads a pre-trained `RandomForestRegressor` (`random_forest_model.joblib`, trained in `algiers-weather-forecast-RF.ipynb`) and predicts weather variables from calendar features (day/month/year).
- **Chart generation** (`draw_chart`) — delegates to `Drawer.py` as a subprocess: wraps the CSV in a `pandasai` `SmartDataframe` and turns a natural-language prompt into a chart, via a free OpenRouter model (`xiaomi/mimo-v2-flash:free`).
- **CSV analysis** (`call_csv_expert`) — delegates to `ExpertCSV.py` as a subprocess: a `langchain_experimental` pandas dataframe agent that answers ad-hoc questions over a CSV (averages, medians, trends, etc.) without generating new files.
- **Chart understanding** (`seeChart`) — sends a generated chart image to a multimodal model (`gpt-4.1-mini`, via `init_chat_model`) for visual analysis/description.
- **Report generation** (`report_generator`) — a nested sub-agent (also on `ChatMistralAI`) with its own 3-step workflow: `define_report_structure` → `generate_all_sections_content` → `create_pdf_from_structure`, producing a formatted PDF (via `reportlab`) with tables and embedded charts.
- **Self-updating rules** (`read_rules`, `overwrite_rules_file`) — the orchestrator can persist behavioral corrections it receives mid-conversation into `RULES.txt`, appended under `"NEW ADDED RULES BY YOU"` and re-read (with `base.txt`) as its system prompt on future runs.

By convention (see `base.txt`), every CSV is expected under `./data/` and every generated chart under `./charts/`.

## Project structure

```
.
├── app.py                            # Streamlit chat UI
├── main.py                           # Orchestrator agent, tools, report sub-agent
├── Drawer.py                         # Chart-drawing subprocess agent (pandasai + OpenRouter)
├── ExpertCSV.py                      # CSV Q&A subprocess agent (langchain_experimental)
├── algiers-weather-forecast-RF.ipynb # Notebook: RandomForest training on Algiers weather data
├── base.txt                          # Base system prompt
├── RULES.txt                         # Self-editable behavioral rules (appended by the agent)
├── data/                             # Source weather CSV data (e.g. Algiers_Weather_Data.csv)
└── requirements.txt
```

## Setup

1. Clone the repo and install dependencies:

   ```bash
   git clone https://github.com/ibrahim-aboud/weather-AI-assistant.git
   cd weather-AI-assistant
   pip install -r requirements.txt
   ```

2. Create a `.env` file in the project root with:

   ```
   MISTRAL_API_KEY=your_mistral_api_key
   MISTRAL_MODEL_NAME=your_mistral_model_name
   MISTRAL_API_BASE=https://api.mistral.ai/v1
   OPENAI_API_KEY=your_openai_api_key      # used by seeChart (gpt-4.1-mini vision)
   API_KEY=your_openrouter_api_key         # used by Drawer.py for chart generation
   ```

   Note: `ExpertCSV.py` currently reuses `MISTRAL_API_KEY` as its OpenRouter credential — since it points at `https://openrouter.ai/api/v1`, that key needs to actually be a valid OpenRouter key for that agent to work. Worth aligning this with `Drawer.py`'s `API_KEY` variable, or giving `ExpertCSV.py` its own env var.

3. Run the app:
   ```bash
   streamlit run app.py
   ```
   Or use the orchestrator directly from the command line:
   ```bash
   python main.py
   ```

## Notes

- `random_forest_model.joblib` is loaded at prediction time — regenerate it from `algiers-weather-forecast-RF.ipynb` if it isn't present in your checkout.
- Chart and report outputs are written to `./charts` and the project root respectively at runtime.
- `RULES.txt` starts empty aside from the `"NEW ADDED RULES BY YOU"` marker — it's populated at runtime as the agent is corrected. When the user critics the agent for **incorrect behavior** the agent automatically adds the critics as new rules to the `RULES.txt` file.
- 
## Contributors
 
This project was built as a course project by:
- Hamza Arab — [GitHub](https://github.com/jmsB00nd)
- Lotfi Djoghri — [GitHub](https://github.com/dj-lotfi)
- Rayane Bouyakoub — [GitHub](https://github.com/rayane-bouyakoub)
- Ibrahim Aboud — [GitHub](https://github.com/ibrahim-aboud)
