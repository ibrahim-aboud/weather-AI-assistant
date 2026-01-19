import re
import matplotlib.pyplot as plt
from reportlab.platypus import Table, TableStyle, Image
from reportlab.lib import colors
import os
import json
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from fileinput import filename
from langchain_core.messages import HumanMessage, SystemMessage
from typing import Annotated
from langgraph.prebuilt import InjectedState
from typing import Optional
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
import subprocess
import sys
import shutil
import pandas as pd
from joblib import load
import matplotlib.pyplot as plt


@tool
def define_report_structure(
    topic: str, 
    report_type: str = "general",    
    state: Annotated[dict, InjectedState] = None  # Injected by framework
) -> str:
    """
    Define the structure for a report on a given topic using LLM.

    Args:
        topic: The main topic of the report
        report_type: Type of report (general, technical, business, research)

    Returns a JSON string with the report structure including sections and subsections.
    """
    # Access conversation history from state
    messages = state.get("messages", []) if state else []
    context = "\n".join([
        f"{msg.type}: {msg.content[:100]}" 
        for msg in messages[-3:] if hasattr(msg, 'content')
    ])

    # Get LLM instance
    define_report_structure_llm = ChatMistralAI(
        model=os.environ["MISTRAL_MODEL_NAME"],
        temperature=0.3,  # Lower temperature for structured output
        api_key=os.environ["MISTRAL_API_KEY"],
        base_url=os.environ["MISTRAL_API_BASE"]
    )
    
    prompt = ("Your task is to create a structured skeleton for a report based on a given dialogue exchange between a user and "
    "an AI. Your primary goal is to ensure the organizational clarity of the report while avoiding repetition of data "
    "across different sections. Here's how you will proceed:\n"
    "- Review and Understand the Data: Begin by thoroughly analyzing the attached data to understand its content,"
    "scope, and relevance. Categorize the data into primary themes, topics, or categories, which will serve as the "
    "foundational elements of your report structure.\n"
    "- Identify Unique Sections: Based on your analysis, identify distinct sections for the report. These sections "
    "should be mutually exclusive to prevent overlap and ensure that each piece of data is only presented once. "
    "Consider creating sections such as Introduction, Background, Methodology, Findings, Discussion, Conclusion, and "
    "Recommendations, but tailor them to the specificity and needs of the data.\n"
    "- Create Section Headings and Subheadings: Develop clear and descriptive headings and subheadings for each section "
    "and subsection within the report. These should reflect the main themes or topics derived from the data. Ensure that "
    "the headings and subheadings are logically ordered to guide the reader through the report in a coherent manner.\n"
    "- Allocate Data to Sections: Carefully place each piece of data under the most relevant section or subsection. If "
    "a piece of data seems to fit in more than one section, decide which aspect of the data is most pertinent to the "
    "section's focus and place it accordingly. Consider creating bullet points or a numbered list under each section "
    "or subsection where the specific data points or findings will be discussed.\n"
    "- Avoiding Repetition: To avoid data repetition, create a checklist of all data points and mark them as you "
    "allocate them to sections. Once a data point has been placed, it should not appear in another section unless it "
    "is being referenced or compared in a way that adds new information or insight. Keep in mind that this is very very"
    " important. The fate of the world depends on this.\n"
    "- Introduction and Conclusion Sections: In the Introduction, outline the aim of the report and summarise the data "
    "sources and methods of analysis without delving into specific data. In the Conclusion, summarise the key findings "
    "and insights derived from the data, again without repeating specific data points.\n"
    "- Cross-Referencing: If it's essential to refer to a piece of data in more than one section for comparative or "
    "analytical reasons, use cross-referencing. Mention that the detailed data is presented in a specific section and "
    "refer the reader to that section for detailed analysis. This approach ensures clarity without redundancy.\n"
    "- Review for Consistency and Completeness: Once the skeleton is laid out, review it to ensure that the structure "
    "is logical, and the flow from one section to the next is smooth. Verify that all relevant data is included and "
    "properly placed within the skeleton.\n"
    "Proceed with these steps in mind, ensuring that the final skeleton serves as a clear, organized, and concise "
    "blueprint for creating the full report, free from redundant data across sections."
    "\n\nReturn ONLY valid JSON in this format:\n"
    "{\n"
    '  "title": "Report Title",\n'
    '  "sections": [\n'
    "    {\n"
    '      "heading": "Section Name",\n'
    '      "subsections": ["Subsection 1", "Subsection 2, ..."]\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    f"Topic: {topic}\nReport Type: {report_type}\nContext from conversation: {context}\n\n"
    )


    try:
        response = define_report_structure_llm.invoke(prompt)
        # Extract JSON from response (in case LLM adds extra text)
        content = response.content.strip()
        
        # Try to find JSON in the response
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        # Validate it's valid JSON
        json.loads(content)
        return content  # ADD THIS LINE - was missing!
        
    except Exception as e:
        return f"Error defining report structure: {str(e)}"
    


@tool
def generate_all_sections_content(
    structure_json: str,
    conversation_context: str,
    state: Annotated[dict, InjectedState] = None
) -> str:
    """
    Generate content for ALL sections and subsections at once based on the report structure.
    This ensures all subsections get content in a single call.
    
    Args:
        structure_json: JSON string with report structure from define_report_structure
        conversation_context: The dialogue/research context to use, contains all points to be included in the report, the exact path to every figure/chart in addition to a thorough analysis of each
    
    Returns:
        JSON string mapping ALL subsection headings to their content
    """
    try:
        if isinstance(structure_json, str):
            structure = json.loads(structure_json)
        else:
            structure = structure_json
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid structure JSON: {str(e)}"})
    
    # Extract all subsections across all sections
    all_subsections = []
    section_subsection_map = {}  # Track which subsections belong to which section
    
    for section in structure.get('sections', []):
        section_name = section.get('heading', '')
        subsections = section.get('subsections', [])
        section_subsection_map[section_name] = subsections
        all_subsections.extend(subsections)
    
    # Build comprehensive prompt
    COMPREHENSIVE_PROMPT = f"""You are writing a comprehensive research report titled: {structure.get('title', 'Report')}

The report has the following structure:
"""
    
    for section in structure.get('sections', []):
        COMPREHENSIVE_PROMPT += f"\n**{section.get('heading', '')}**\n"
        for subsection in section.get('subsections', []):
            COMPREHENSIVE_PROMPT += f"  - {subsection}\n"
    
    COMPREHENSIVE_PROMPT += (
    """
    CRITICAL TASK: Generate detailed content for EVERY subsection listed above, based on the conversation context provided

    OUTPUT FORMAT: Return a valid JSON object where each key is a subsection name and the value is its content.

    Content Guidelines:
    - Write 2-4 (or more if you needed) comprehensive paragraphs for each subsection
    - Separate paragraphs with an newline (\\n)
    - Include specific data, statistics, and examples
    - Use markdown tables for data: (this is just an example, they can have any number of columns/rows)
    | Header 1 | Header 2 |
    |----------|----------|
    | Data 1   | Data 2   |
    |----------|----------|

    - IF YOU SEE CHART PATH IN CONTEXT USE IT, Use charts for visualizations, you can only use charts/figures already generated through the conversation (context), in that case use the template below, you can infer the chart's path from the context of the conversation
    [CHART:path] {./example/path/to/image.png} 


    

    - Avoid repetition between subsections
    - Make each subsection substantive and informative
    - List format rules:
        Do NOT put multiple numbered items on the same line (e.g. avoid: '1. A 2. B').
        Make sure to put each item on its own line by separating with newlines.

    Use explicit fields for formatting (no inline asterisks).
    Always escape or replace characters that break parsing


    Use the context below to inform your content:
    """ 
    +conversation_context+
    
    """
    Return ONLY a JSON object with ALL subsections as keys.

    Example structure:
    {{
    "Subsection 1 Name": "Detailed content here...\\n\\nMore paragraphs...",
    "Subsection 2 Name": "Content with data...\\n\\n| Year | Value |\\n|------|-------|\\n| 2020 | 100 |",
    "Subsection 3 Name": "Analysis with chart...\\n\\n[CHART:bar] {{\\"A\\": 10, \\"B\\": 20}}"
    }}

    "COMPREHENSIVE_PROMPT += LIST_FORMAT_INSTRUCTIONS",

    IMPORTANT: Include ALL {len(all_subsections)} subsections in your response.
    """
    )
    
    llm = ChatMistralAI(
        model=os.environ["MISTRAL_MODEL_NAME"],
        temperature=0.7,
        api_key=os.environ["MISTRAL_API_KEY"],
        base_url=os.environ["MISTRAL_API_BASE"]
    )
    
    try:
        response = llm.invoke(COMPREHENSIVE_PROMPT)
        content = response.content.strip()
        
        # Extract JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        # Validate JSON
        parsed = json.loads(content)
        
        # Ensure all subsections are present
        complete_content = {}
        for subsection in all_subsections:
            if subsection in parsed:
                complete_content[subsection] = parsed[subsection]
            else:
                # Fallback: generate minimal content for missing subsections
                complete_content[subsection] = f"Content for {subsection} is being developed. This section will address key aspects of {subsection} in the context of the report topic."
        
        # Log what was generated
        print(f"\n[DEBUG] Generated content for {len(complete_content)}/{len(all_subsections)} subsections")
        missing = set(all_subsections) - set(complete_content.keys())
        if missing:
            print(f"[WARNING] Missing subsections: {missing}")
        
        # Save generated content to a temp JSON file and return its path
        content_json = json.dumps(complete_content, ensure_ascii=False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.abspath(f"report_content_{timestamp}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content_json)
        print(f"[DEBUG] Saved generated content to: {out_path}")
        return out_path
        
    except json.JSONDecodeError as e:
        # Fallback: create placeholder content for all subsections
        fallback = {sub: f"Error generating content: {str(e)}" for sub in all_subsections}
        return json.dumps(fallback, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"Generation error: {str(e)}"})
    
def parse_markdown_table(table_text: str) -> list[list[str]]:
    """Parse a markdown table into a list of lists."""
    lines = [line.strip() for line in table_text.strip().split('\n') if line.strip()]
    
    # Remove separator line (the one with |---|---|)
    lines = [line for line in lines if not re.match(r'^\|[\s\-\|:]+\|$', line)]
    
    table_data = []
    for line in lines:
        # Remove leading/trailing pipes and split
        cells = [cell.strip() for cell in line.strip('|').split('|')]
        table_data.append(cells)
    
    return table_data


def create_chart_from_data(data_dict: dict, chart_type: str = 'bar') -> str:
    """Create a chart image from data dictionary and return the file path."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    labels = list(data_dict.keys())
    values = [float(v) for v in data_dict.values()]
    
    if chart_type == 'bar':
        ax.bar(labels, values, color='#3498db')
        ax.set_ylabel('Value')
    elif chart_type == 'line':
        ax.plot(labels, values, marker='o', color='#e74c3c', linewidth=2)
        ax.set_ylabel('Value')
    elif chart_type == 'pie':
        ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
        ax.axis('equal')
    
    if chart_type != 'pie':
        plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save to temp file
    temp_path = f"temp_chart_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    plt.savefig(temp_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return temp_path


# ...existing code...

@tool
def create_pdf_from_structure(structure_json: str, content_by_section: str, filename: Optional[str] = None) -> str:
    """
    Create a PDF report with support for tables and charts.
    
    Args:
        structure_json: JSON string containing the report structure
        content_by_section: JSON string mapping subsection names to their content (flat dict)
        filename: Optional filename for the PDF
    """
    try:
        if isinstance(structure_json, str):
            structure = json.loads(structure_json)
        else:
            structure = structure_json

        # If content_by_section is a file path, load it; otherwise parse JSON/string/dict
        if isinstance(content_by_section, str) and os.path.exists(content_by_section):
            with open(content_by_section, "r", encoding="utf-8") as f:
                content_map = json.load(f)
        elif isinstance(content_by_section, str):
            content_map = json.loads(content_by_section)
        else:
            content_map = content_by_section

        print(f"\n[DEBUG] PDF Generation - Structure sections: {len(structure.get('sections', []))}")
        print(f"[DEBUG] PDF Generation - Content keys: {len(content_map)}")
        print(f"[DEBUG] Content map keys: {list(content_map.keys())[:5]}...")
            
    except (json.JSONDecodeError, TypeError) as e:
        return f"Error parsing inputs: {str(e)}"
    
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.pdf"
    
    if not filename.endswith('.pdf'):
        filename += '.pdf'
    
    save_path = os.path.abspath(filename)
    doc = SimpleDocTemplate(save_path, pagesize=letter,
                           rightMargin=72, leftMargin=72,
                           topMargin=72, bottomMargin=18)
    
    elements = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'],
                                 fontSize=24, textColor=colors.HexColor('#2C3E50'),
                                 spaceAfter=30, alignment=TA_CENTER, bold=True)
    
    heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'],
                                   fontSize=16, textColor=colors.HexColor('#34495E'),
                                   spaceAfter=12, spaceBefore=20, bold=True)
    
    subheading_style = ParagraphStyle('CustomSubHeading', parent=styles['Heading3'],
                                      fontSize=14, textColor=colors.HexColor('#5D6D7E'),
                                      spaceAfter=10, spaceBefore=15, bold=True)
    
    body_style = ParagraphStyle('CustomBody', parent=styles['BodyText'],
                                fontSize=11, alignment=TA_JUSTIFY,
                                spaceAfter=12, leading=16)
    
    # Add title and date
    elements.append(Paragraph(structure.get('title', 'Report'), title_style))
    elements.append(Spacer(1, 0.2 * inch))
    
    date_text = f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
    elements.append(Paragraph(date_text, styles['Italic']))
    elements.append(Spacer(1, 0.5 * inch))
    
    temp_chart_files = []
    
    # Process sections
    for section in structure.get('sections', []):
        section_heading = section.get('heading', '')
        elements.append(Paragraph(section_heading, heading_style))
        
        # Process subsections
        for subsection in section.get('subsections', []):
            subsection_heading = subsection if isinstance(subsection, str) else subsection.get('heading', '')
            elements.append(Paragraph(subsection_heading, subheading_style))
            
            # Get subsection content from flat dict
            subsection_content = content_map.get(subsection_heading, '')
            
            if not subsection_content:
                print(f"[WARNING] No content found for subsection: {subsection_heading}")
                elements.append(Paragraph(f"[Content pending for {subsection_heading}]", body_style))
                continue

            
            
            # Parse content for tables/charts
            parts = re.split(r'(\|[^\n]+\|(?:\n\|[^\n]+\|)+|\[CHART:\w+\]\s*\{[^}]+\})', subsection_content)
            
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                
                # Markdown table
                if part.startswith('|') and '\n|' in part:
                    table_data = parse_markdown_table(part)
                    if table_data:
                        t = Table(table_data, hAlign='LEFT')
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
                            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                            ('FONTSIZE', (0, 0), (-1, 0), 11),
                            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                            ('GRID', (0, 0), (-1, -1), 1, colors.black),
                            ('FONTSIZE', (0, 1), (-1, -1), 10),
                        ]))
                        elements.append(t)
                        elements.append(Spacer(1, 0.2 * inch))
                
                # Chart
                # [CHART:path] {./example/path/to/image.png} 
                elif part.startswith('[CHART:'):
                    #match = re.match(r'\[CHART:(\w+)\]\s*(\{[^}]+\})', part)
                    match = re.match(r'\[CHART:([^\]]+)\]\s*\{([^}]+)\}', part)
                    if match:
                        chart_type = match.group(1).lower()
                        path = match.group(2)
                        try:
                            img = Image(path, width=5*inch, height=3*inch)
                            elements.append(img)
                            elements.append(Spacer(1, 0.2 * inch))
                        except Exception as e:
                            print(f"[ERROR] Chart generation failed: {e}")
                
                # Regular text
                else:
                    paragraphs = part.split('\n\n')
                    for para in paragraphs:
                        if para.strip():
                            elements.append(Paragraph(para.strip(), body_style))
                            elements.append(Spacer(1, 0.1 * inch))
        
        elements.append(Spacer(1, 0.3 * inch))
    
    # Build PDF
    doc.build(elements)
    
    # Cleanup temp files
    for temp_file in temp_chart_files:
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception as e:
            print(f"[WARNING] Could not delete temp file {temp_file}: {e}")
    
    return f"PDF successfully created: {save_path}\nSections: {len(structure.get('sections', []))}\nFile size: {os.path.getsize(save_path):,} bytes"



import requests


@tool
def get_current_time(timezone: str) -> dict:
    """
    Get current date and time for a given IANA timezone
    (e.g. 'Europe/Paris', 'Africa/Algiers').
    """
    url = f"https://worldtimeapi.org/api/timezone/{timezone}"
    r = requests.get(url, timeout=5)
    r.raise_for_status()
    return r.json()


@tool
def look_into_folder(folder_path) -> str:
    """
    fetch all content (file or directory) of the folder in the path : folder_path
    """
    content = [f for f in os.listdir(folder_path) ]
    return content


@tool
def search_online(query: str) -> str:
    """
    Perform a lightweight online search (DuckDuckGo Instant Answer) and return a small JSON summary.
    """
    if not query or not query.strip():
        return json.dumps({"error": "Empty query"}, ensure_ascii=False)
    try:
        import requests  # local import to avoid changing global state
        params = {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        resp = requests.get("https://api.duckduckgo.com/", params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        # Prefer abstract if available
        summary = data.get("AbstractText") or data.get("Abstract") or ""
        links = []
        for item in data.get("RelatedTopics", [])[:8]:
            if isinstance(item, dict):
                if item.get("FirstURL"):
                    links.append(item.get("FirstURL"))
                # Nested topics
                for t in item.get("Topics", [])[:4]:
                    if isinstance(t, dict) and t.get("FirstURL"):
                        links.append(t.get("FirstURL"))
        # If no abstract, build a short summary from related texts
        if not summary:
            texts = []
            for item in data.get("RelatedTopics", [])[:6]:
                if isinstance(item, dict) and item.get("Text"):
                    texts.append(item.get("Text"))
                for t in item.get("Topics", [])[:2]:
                    if isinstance(t, dict) and t.get("Text"):
                        texts.append(t.get("Text"))
            summary = " ".join(texts)[:1500]
        result = {"query": query, "source": "duckduckgo", "summary": summary, "links": links}
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e), "query": query}, ensure_ascii=False)



@tool
def draw_chart(csvPath: str, prompt: str, filename:str) -> tuple[str,str]:
    """
    Runs Drawer.py to call a drawer AI, give it the csvPath to the .csv file and the prompt to specify what chart to actually generate, also give a file name to the image (end with .png), according to the prompt
    the file will return a tuple of the file name paired with it's exact save path, in the case of an error it will return a tuple of error message and None
    """
    print("CSV :" , csvPath)
    print("PROMPT:", prompt)
    print("filename", filename)
    try:
        result = subprocess.run(
            [
                sys.executable,
                "Drawer.py",
                "--csvPath", csvPath,
                "--prompt", prompt,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        source_dir = r"./exports/charts"
        target_dir = r"./charts"
        new_name = filename  # set the desired new filename

        # ensure target directory exists
        os.makedirs(target_dir, exist_ok=True)

        # list files in source directory
        files = [
            f for f in os.listdir(source_dir)
            if os.path.isfile(os.path.join(source_dir, f))
        ]



        # take the first (and assumed only) image
        src_file = os.path.join(source_dir, files[0])
        dst_file = os.path.join(target_dir, new_name)

        # move + rename
        shutil.move(src_file, dst_file)

        # for name in os.listdir(source_dir):
        #     path = os.path.join(source_dir, name)
        #     if os.path.isfile(path):
        #         os.remove(path)
        #     else:
        #         shutil.rmtree(path)
        print("i will return",(filename,target_dir) )
        return (filename,target_dir)
    except subprocess.CalledProcessError as e:
        return f"Drawer.py failed:\n{e.stderr}"
    


@tool
def call_csv_expert(csvPath: str, prompt: str) -> None:
    """
    Runs ExpertCSV.py to call an agent who can see the content of the csv file and answer any question,
    it uses advanced panda libraries to compute values like averages, median and other advanced methods 
    to extract relevant info from the data, you can ask any question you see necessary if you want
    a specific info from the csv.
    csvPath : the exact path to the csv path you want to analyse
    prompt : the question you want to ask the agent who has access to the csv file
    the agent should output his "outloud thinking" and end with a final answer, it cannot generate csv file however
    """
    print("CSV :" , csvPath)
    print("PROMPT:", prompt)
    try:
        result = subprocess.run(
            [
                sys.executable,
                "ExpertCSV.py",
                "--csvPath", csvPath,
                "--prompt", prompt,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return result

    except subprocess.CalledProcessError as e:
        return f"ExpertCSV.py failed:\n{e.stderr}"
    


@tool
def predict_weather_day(date_str,path_to_source_csv):
    """
    Predicts weather based on simple Day/Month/Year inputs and the path to csv
    date_str : a string of the following format 'YYYY-MM-DD', corresponding to the date that you want to get predicted
    path_to_source_csv : path to the csv file containing the columns that the model is supposed to predict
    returns : a descriptive pandas series with each column in the source csv having a predicted value in the specified date
    """
    df = pd.read_csv(path_to_source_csv) 

    df['time'] = pd.to_datetime(df['time'])

    # 2. Sort the DataFrame by 'time' in ascending order
    df = df.sort_values(by='time', ascending=True)

    # 3. Set 'time' as the index
    df.set_index('time', inplace=True)

    deleted_columns = [
                    'sunrise (iso8601)',
                    'sunset (iso8601)',
                    ]


    df.drop(columns=deleted_columns, inplace=True)
    # Convert input string to datetime
    y = df
    dt = pd.to_datetime(date_str)
    model = load("random_forest_model.joblib")
    # Create feature dataframe explicitly
    features = pd.DataFrame({
        'day': [dt.day],
        'month': [dt.month],
        'year': [dt.year]
    })
    
    # Predict
    prediction = model.predict(features)
    
    # Format result
    return pd.Series(prediction[0], index=y.columns)


@tool
def predict_weather_interval(start_date,end_date,path_to_source_csv,destination_csv_name):
    """
    Predicts weather (different columns) in an interval from start_date to end_date based on simple Day/Month/Year inputs and the path to csv
    start_date : a string of the following format 'YYYY-MM-DD', corresponding to the start date of the interval in which you wish to see a prediction
    end_date : a string of the following format 'YYYY-MM-DD', corresponding to the end date of the interval in which you wish to see a prediction
    path_to_source_csv : path to the csv file containing the columns that the model is supposed to predict
    destination_csv_name : name of the csv file where the prediction is going to be saved
    returns : pandas dataframe containing the prediction for every day in the date interval of every column that was in the source csv
    """
    def create_date_features(index):
        # Create a temporary DataFrame to hold features
        X = pd.DataFrame(index=index)
        
        # Extract simple calendar features
        X['day'] = X.index.day       # 1-31
        X['month'] = X.index.month   # 1-12
        X['year'] = X.index.year     # e.g., 2020
        
        return X[['day', 'month', 'year']]
    
    df = pd.read_csv(path_to_source_csv) 

    df['time'] = pd.to_datetime(df['time'])

    # 2. Sort the DataFrame by 'time' in ascending order
    df = df.sort_values(by='time', ascending=True)

    # 3. Set 'time' as the index
    df.set_index('time', inplace=True)

    deleted_columns = [
                    'sunrise (iso8601)',
                    'sunset (iso8601)',
                    ]


    df.drop(columns=deleted_columns, inplace=True)
    print(f"Generating forecast from {start_date} to {end_date}...")

    # Create the date range
    future_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    X_future = create_date_features(future_dates)
    print(f"Predicting {len(X_future)} days into the future...")
    model = load("random_forest_model.joblib")
    future_preds_array = model.predict(X_future)
    df_future = pd.DataFrame(future_preds_array, index=future_dates, columns=df.columns)
    df_future.to_csv("./data/" + destination_csv_name, index=True)
    print("predictions saved at : ", "./data/"+destination_csv_name)
    return df_future


from base64 import b64encode

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI

@tool
def seeChart(path_to_chart,prompt):
    """
    provided a path_to_chart which is an exact path to an image (usually a figure), the method returns a visual analysis, the pompt can be specific to look for details in the image
    path_to_chart : exact path to the image (.jpg or .png doesn't matter)
    prompt : string containing what you need to be analysed (example : Describe the trend shown in this chart, give a detailed description of the figure ..etc)
    """
    load_dotenv(override=True)
    model = init_chat_model('gpt-4.1-mini')
    message = {
        'role':'user',
        'content':[
            {'type': 'text', 'text': prompt},
            {'type': 'image', 'base64': b64encode(open(path_to_chart,'rb').read()).decode(),'mime_type' : 'image/png'}
        ]
    }
    response = model.invoke([message])
    return response.content

@tool
def report_generator(prompt):
    """
    This report generator is responsible of generating a full pdf whose content is mainly affected by the prompt you provide
    the prompt should include all the main information that must be included in the report
    if you want to include figures, each figure must be paired with an exact path to it, with a thorough analysis
    include the main points to talk about in the pdf as well in addition to any other information that would help enrich the content of the pdf
    """
    load_dotenv(override=True)

    # Initialize LLM

    llm = ChatMistralAI(
        model=os.environ["MISTRAL_MODEL_NAME"],
        temperature=0.2,
        api_key=os.environ["MISTRAL_API_KEY"],
        base_url=os.environ["MISTRAL_API_BASE"]
    )
    tools = [define_report_structure, generate_all_sections_content, create_pdf_from_structure, look_into_folder, search_online]

    # Update system prompt
    system_text = (
        "You are a professional report writer assistant, communicating only with the Orchestrator\n\n"
        "WORKFLOW FOR CREATING REPORTS:\n\n"
        "1. DEFINE STRUCTURE using define_report_structure\n"
        "   - Returns JSON with title, sections, and subsections\n"
        "   - Make sure to include a section for references if applicable\n"
        "   - Store this structure for later use\n\n"
        "2. GENERATE ALL CONTENT using generate_all_sections_content\n"
        "   - Pass the ENTIRE structure_json from step 1\n"
        "   - Pass conversation context for content research, this information is provided to you by the Orchestrator who will tell you exactly what content to include\n"
        "   - when you recieve path to images of figures, INCLUDE ALL THESE PATHS IN THE CONTEXT OF generate_all_sections_content\n"         
        "   - Use data from look_into_folder or search_online to enrich content\n" 
        "   - This generates content for ALL subsections in ONE call\n"
        "   - Make sure to include data, tables, and charts as needed\n" 
        "   - when passing the figure related context to generate_all_sections_content, every figure must have its complete path in addition to a thorough analysis of it, all of which should've been passed by the orchestrator, don't halucinate\n"
        "   - IF you have access to tools/agents that can generate data analysis/figures, use them\n"
        "   - Returns a JSON dict mapping each subsection to its content\n"
        "   - Store this content mapping for step 3\n\n"
        "3. CREATE PDF using create_pdf_from_structure\n"
        "   - Pass structure_json from step 1\n"
        "   - Pass content_by_section (the JSON from step 2)\n"
        "   - Optionally specify filename\n\n"
        "CRITICAL RULES:\n"
        "- You MUST call generate_all_sections_content ONLY ONCE with the full structure\n"
        "- Do NOT call it multiple times for different sections\n"
        "- The tool handles ALL sections and subsections in one go\n"
        "- Simply pass the results directly to create_pdf_from_structure\n\n"
        "Example conversation flow:\n"
        "User: Create a report on climate change in Algeria\n"
        "1. Call define_report_structure(topic='Climate Change in Algeria', report_type='general')\n"
        "2. Call generate_all_sections_content(structure_json=<from step 1>, conversation_context='Climate change in Algeria...')\n"
        "3. Call create_pdf_from_structure(structure_json=<from step 1>, content_by_section=<from step 2>)\n"
        "4. Respond: 'Report created successfully at: <path>'\n\n"
        "Always follow the 3-step workflow: Define → Generate All → Create PDF."
        "AFTER YOU CREATE THE PDF, END THE CONVERSATION"
    )

    # Create checkpointer for conversation memory
    memory = InMemorySaver()
    generated_pdf = False
    # Create agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_text,
        checkpointer=memory
    )

    # Start conversation loop
    thread_id = "another_id"
    config = {"configurable": {"thread_id": thread_id}}
    print(f"PDFs will be saved to: {os.getcwd()}\n")


    user_input = prompt
    
    try:
        print("\nAgent: ", end="", flush=True)
        
        # Use stream_mode="values" to get the latest state
        last_message = None
        
        for chunk in agent.stream(
            {"messages": [("user", user_input)]},
            config=config,
            stream_mode="updates"
        ):
            # chunk is a dict with node names as keys
            for node_name, node_output in chunk.items():
                if "messages" in node_output:
                    for msg in node_output["messages"]:
                        if isinstance(msg, AIMessage):
                            if msg.content:
                                print(msg.content)
                            if msg.tool_calls:
                                for tool_call in msg.tool_calls:
                                    print(f"  [Calling tool: {tool_call['name']}]")
                        elif isinstance(msg, ToolMessage):
                            if "successfully created" in msg.content:
                                print(f"  ✓ {msg.content}")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()   

    return "Report generated sucessfully"



@tool
def overwrite_rules_file(new_content: str) -> str:
    """
    Overwrites the additional Rules to follow with the provided string content.
    use this method when the user gives you ciritics because you did something that he did not appreciate
    or used the wrong method to solve a given problem
    so, to remind you and not commit the same mistake again, you have to update the set of rules that govern you
    by providing new_content which is a new set of rules that must guarantee that you should not do this error again
    NO NEED TO REWRITE ANYTHING THAT PRECEDES THE TITLE : "NEW ADDED RULES BY YOU"

    Args:
        new_content (str): The text that will replace the current content of RULES.txt.

    Returns:
        str: Confirmation message indicating success or failure.
    """
    try:
        with open("./RULES.txt", "w", encoding="utf-8") as f:
            f.write(new_content)
        return "RULES.txt has been successfully overwritten."
    except Exception as e:
        return f"Failed to overwrite RULES.txt: {e}"
    


@tool
def read_rules() -> str:
    """
    Read the rules that govern how you, the assistant, should work with the user
    """
    try:
        with open("./base.txt", "r", encoding="utf-8") as f_base:
            base_content = f_base.read()
        with open("./RULES.txt", "r", encoding="utf-8") as f_rules:
            rules_content = f_rules.read()
        return base_content + rules_content
    except Exception as e:
        return f"Failed to read and concatenate files: {e}"
    

"""Create a LangChain agent with structured report generation capabilities."""

from dotenv import load_dotenv

def create_weather_agent():
    load_dotenv(override=True)

    # Initialize LLM

    llm = ChatMistralAI(
        model=os.environ["MISTRAL_MODEL_NAME"],
        temperature=0.2,
        api_key=os.environ["MISTRAL_API_KEY"],
        base_url=os.environ["MISTRAL_API_BASE"]
    )

    # Update tools list - replace generate_section_content with generate_all_sections_content
    #tools = [get_current_time,define_report_structure, generate_all_sections_content, create_pdf_from_structure, look_into_folder, search_online,draw_chart,call_csv_expert,predict_weather_interval,predict_weather_day,seeChart]
    tools = [get_current_time, look_into_folder, search_online,draw_chart,call_csv_expert,predict_weather_interval,predict_weather_day,seeChart,report_generator,read_rules,overwrite_rules_file]
    with open("base.txt", "r", encoding="utf-8") as f1:
        base_content = f1.read()

    with open("RULES.txt", "r", encoding="utf-8") as f2:
        rules_content = f2.read()
    # Update system prompt

    #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


    system_text = (base_content+rules_content)


    #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


    # Create checkpointer for conversation memory
    memory = InMemorySaver()
    
    # Create agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_text,
        checkpointer=memory
    )
    return agent

if __name__ == "__main__":
    agent = create_weather_agent()
    # Start conversation loop
    thread_id = "conversation-1"
    config = {"configurable": {"thread_id": thread_id}}

    print("Chat with Report Agent (type 'quit' to exit)")
    print("-" * 50)
    print(f"PDFs will be saved to: {os.getcwd()}\n")

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        
        try:
            print("\nAgent: ", end="", flush=True)
            
            # Use stream_mode="values" to get the latest state
            last_message = None
            
            for chunk in agent.stream(
                {"messages": [("user", user_input)]},
                config=config,
                stream_mode="updates"
            ):
                # chunk is a dict with node names as keys
                for node_name, node_output in chunk.items():
                    if "messages" in node_output:
                        for msg in node_output["messages"]:
                            if isinstance(msg, AIMessage):
                                if msg.content:
                                    print(msg.content)
                                if msg.tool_calls:
                                    for tool_call in msg.tool_calls:
                                        print(f"  [Calling tool: {tool_call['name']}]")
                            elif isinstance(msg, ToolMessage):
                                if "successfully created" in msg.content:
                                    print(f"  ✓ {msg.content}")
            
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()   
