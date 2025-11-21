import streamlit as st
import requests
import pandas as pd
import os
from dotenv import load_dotenv
from PIL import Image
import json
import io
import base64
import xlsxwriter
import traceback

# ----------------- CONFIGURATION -----------------
st.set_page_config(
    page_title="DataForge Pro | AI Excel Agent",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Fallback for Streamlit Cloud Secrets
if not GOOGLE_API_KEY:
    try:
        GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    except:
        pass

# ----------------- CUSTOM CSS (GLASSMORPHISM) -----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        color: #2d3436;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* Glassmorphism Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
        padding: 2rem;
        margin-bottom: 1.5rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid rgba(0,0,0,0.05);
    }

    /* Headings */
    h1, h2, h3 {
        color: #2d3436;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #6c5ce7 0%, #a29bfe 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(108, 92, 231, 0.3);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(108, 92, 231, 0.4);
    }

    /* Chat Bubbles */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 10px;
        max-height: 400px;
        overflow-y: auto;
        padding: 10px;
    }
    .user-bubble {
        align-self: flex-end;
        background: #6c5ce7;
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 0 18px;
        max-width: 80%;
        font-size: 0.95rem;
        box-shadow: 0 2px 5px rgba(108, 92, 231, 0.2);
    }
    .ai-bubble {
        align-self: flex-start;
        background: white;
        color: #2d3436;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 0;
        max-width: 80%;
        font-size: 0.95rem;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    
    /* Reasoning Box */
    .reasoning-box {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 20px;
        font-size: 0.9rem;
        color: #0d47a1;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- STATE MANAGEMENT -----------------
if "df" not in st.session_state:
    st.session_state.df = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "reasoning" not in st.session_state:
    st.session_state.reasoning = ""
if "file_bytes" not in st.session_state:
    st.session_state.file_bytes = None
if "file_type" not in st.session_state:
    st.session_state.file_type = None

# ----------------- FUNCTIONS -----------------

def get_gemini_response(file_content, mime_type):
    """Call Gemini API for Intelligent Extraction"""
    if not GOOGLE_API_KEY:
        st.error("❌ API Key missing.")
        return None

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GOOGLE_API_KEY}"
    b64_data = base64.b64encode(file_content).decode('utf-8')
    
    prompt = """
    You are an expert Data Extraction AI with human-like reasoning capabilities.
    
    YOUR TASK:
    1.  **Analyze** the document image. Determine if it's an Invoice, Inventory List, Bank Statement, or generic table.
    2.  **Infer Headers**: Look at the data. If headers are missing or ambiguous, create logical, professional headers.
    3.  **Extract Data**: Extract the tabular data accurately.
    4.  **Standardize**: 
        -   Convert strings like "$1,200.00" to numeric `1200.00`.
        -   Fix common OCR errors.
    
    OUTPUT FORMAT (Strict JSON):
    {
        "reasoning": "Explain your thought process here...",
        "data": [
            {"column_name": "value", ...},
            ...
        ]
    }
    """
    
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime_type, "data": b64_data}}
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "response_mime_type": "application/json"
        }
    }
    headers = {'Content-Type': 'application/json'}

    try:
        response = requests.post(api_url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text']
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

def multimodal_agent(user_query, current_df, file_bytes, file_type):
    """
    Multi-modal Agent that sees the original image AND the dataframe.
    Can answer visual questions OR write code to modify data.
    """
    if not GOOGLE_API_KEY:
        return "❌ API Key missing.", current_df

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GOOGLE_API_KEY}"
    
    # Prepare Context
    columns = current_df.columns.tolist()
    head_csv = current_df.head(5).to_csv(index=False)
    b64_data = base64.b64encode(file_bytes).decode('utf-8')
    
    prompt = f"""
    You are an Expert Multi-modal Data Agent.
    You have access to:
    1. The ORIGINAL DOCUMENT IMAGE (attached).
    2. The EXTRACTED DATAFRAME (`df`).
    
    USER REQUEST: "{user_query}"
    
    DATAFRAME INFO:
    Columns: {columns}
    Sample Data:
    {head_csv}
    
    YOUR GOAL:
    - If the user asks about the visual look (e.g., "What is the logo?", "What address is at the top?"), answer based on the image.
    - If the user wants to MODIFY the data (e.g., "Delete row 1", "Add Total"), write Python code.
    
    OUTPUT FORMAT (Strict JSON):
    {{
        "thought": "Explain your plan...",
        "python_code": "Write python code here if data modification is needed. Otherwise null.",
        "response_text": "Your answer to the user."
    }}
    
    PYTHON RULES:
    - You MUST assign the result back to `df`.
    - Example: `df = df.drop(0)`
    - Example: `df['Total'] = df['Qty'] * df['Price']`
    - Do NOT use markdown in `python_code`.
    """
    
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": file_type, "data": b64_data}}
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "response_mime_type": "application/json"
        }
    }
    headers = {'Content-Type': 'application/json'}

    try:
        response = requests.post(api_url, headers=headers, json=payload)
        response.raise_for_status()
        result_text = response.json()['candidates'][0]['content']['parts'][0]['text']
        result_json = json.loads(result_text)
        
        thought = result_json.get("thought", "")
        code = result_json.get("python_code")
        reply = result_json.get("response_text", "Done.")
        
        # Execute Code if present
        if code:
            local_vars = {"df": current_df.copy(), "pd": pd}
            try:
                exec(code, {}, local_vars)
                new_df = local_vars["df"]
                return f"{reply}", new_df
            except Exception as exec_error:
                return f"⚠️ I tried to run code but failed: {exec_error}", current_df
        else:
            return reply, current_df
        
    except Exception as e:
        return f"❌ Agent Error: {str(e)}", current_df

def convert_df_to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Data')
        workbook = writer.book
        worksheet = writer.sheets['Data']
        
        header_fmt = workbook.add_format({
            'bold': True, 'fg_color': '#6c5ce7', 'font_color': 'white', 'border': 1,
            'font_size': 12, 'font_name': 'Arial'
        })
        body_fmt = workbook.add_format({'border': 1, 'font_name': 'Arial'})
        
        for col_num, value in enumerate(df.columns.values):
            worksheet.write(0, col_num, value, header_fmt)
            
        for i, col in enumerate(df.columns):
            width = max(df[col].astype(str).map(len).max(), len(col)) + 4
            worksheet.set_column(i, i, width, body_fmt)
            
    output.seek(0)
    return output

# ----------------- UI LAYOUT -----------------

# Sidebar
with st.sidebar:
    st.title("💎 DataForge Pro")
    st.caption("Powered by Gemini 2.5 Flash")
    st.markdown("---")
    
    if st.button("🔄 Reset Session"):
        st.session_state.df = None
        st.session_state.chat_history = []
        st.session_state.reasoning = ""
        st.session_state.file_bytes = None
        st.session_state.file_type = None
        st.rerun()
        
    st.markdown("### 📜 Activity Log")
    for msg in st.session_state.chat_history[-5:]:
        role = "👤" if msg["role"] == "user" else "🤖"
        st.caption(f"{role} {msg['content'][:40]}...")

# Main Content
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.title("Intelligent Document Processor")
st.markdown("Upload any document. The AI will analyze, infer context, and extract data like a human expert.")
st.markdown('</div>', unsafe_allow_html=True)

# 1. File Upload Section
if st.session_state.df is None:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("📂 Upload Document (Image/PDF)", type=["jpg", "png", "pdf"])
    
    if uploaded_file:
        col1, col2 = st.columns([1, 2])
        with col1:
            if "image" in uploaded_file.type:
                st.image(uploaded_file, caption="Document Preview", use_column_width=True)
            else:
                st.info("📄 PDF Document Selected")
        
        with col2:
            st.subheader("Ready to Extract")
            st.markdown("Our AI will identify tables and structure automatically.")
            if st.button("🚀 Start Intelligent Extraction", type="primary"):
                with st.spinner("🧠 Analyzing document structure & inferring headers..."):
                    bytes_data = uploaded_file.getvalue()
                    
                    # Store file in session state for the agent
                    st.session_state.file_bytes = bytes_data
                    st.session_state.file_type = uploaded_file.type
                    
                    json_res = get_gemini_response(bytes_data, uploaded_file.type)
                    
                    if json_res:
                        try:
                            result = json.loads(json_res)
                            reasoning = result.get("reasoning", "No reasoning provided.")
                            data = result.get("data", [])
                            
                            st.session_state.reasoning = reasoning
                            st.session_state.df = pd.DataFrame(data)
                            st.session_state.chat_history.append({"role": "ai", "content": f"👋 I've extracted the data. Reasoning: {reasoning}"})
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to parse data: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

# 2. Data Workspace & Chat
else:
    col_data, col_chat = st.columns([1.8, 1.2])
    
    # Left Column: Data View
    with col_data:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        
        # Reasoning Box
        if st.session_state.reasoning:
            st.markdown(f"""
            <div class="reasoning-box">
                <strong>🧠 AI Thought Process:</strong><br>
                {st.session_state.reasoning}
            </div>
            """, unsafe_allow_html=True)
            
        st.subheader("📊 Live Data Preview")
        st.dataframe(st.session_state.df, use_container_width=True, height=500)
        
        # Download
        excel_data = convert_df_to_excel(st.session_state.df)
        st.download_button(
            label="📥 Download Final Excel",
            data=excel_data,
            file_name="professional_export.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # Right Column: AI Agent Chat
    with col_chat:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("💬 AI Data Assistant")
        
        # Chat History
        chat_container = st.container(height=400)
        with chat_container:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="ai-bubble">{msg["content"]}</div>', unsafe_allow_html=True)

        # Input
        with st.form(key="chat_form", clear_on_submit=True):
            user_input = st.text_input("Type your instruction...", placeholder="e.g., Delete the first row")
            submit_btn = st.form_submit_button("Send ➢", type="primary")
            
        if submit_btn and user_input:
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            
            with st.spinner("🤖 Thinking & Looking at document..."):
                response_text, new_df = multimodal_agent(
                    user_input, 
                    st.session_state.df, 
                    st.session_state.file_bytes, 
                    st.session_state.file_type
                )
                st.session_state.df = new_df
                st.session_state.chat_history.append({"role": "ai", "content": response_text})
            
            st.rerun()
            
        st.markdown('</div>', unsafe_allow_html=True)
