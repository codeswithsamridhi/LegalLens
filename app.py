import gradio as gr
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import PyPDF2
from PIL import Image
import pytesseract
import torch

# --- Core AI Model and Functions ---
# Note: Models are loaded once at the start of the application.
# You can use a GPU for faster performance if available.
device = 0 if torch.cuda.is_available() else -1

# Tesseract path for Windows users
try:
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except Exception:
    print("Tesseract not found. Image OCR will not work. Please install Tesseract or run on a system with it already installed.")


def get_legal_document_text(file_path):
    """Extracts text from a PDF or image file."""
    if file_path is None:
        return "Please upload a document first."
    
    file_type = file_path.split('.')[-1].lower()
    
    text = ""
    if file_type == 'pdf':
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text()
        except Exception as e:
            return f"Error reading PDF: {e}"
    elif file_type in ['jpg', 'jpeg', 'png', 'tif', 'tiff']:
        try:
            text = pytesseract.image_to_string(Image.open(file_path))
        except Exception as e:
            return f"Error reading image: {e}. Is Tesseract installed and configured correctly?"
    else:
        return "Unsupported file format. Please upload a PDF or image file."
        
    return text

def analyze_document(document_text):
    """Analyzes a legal document for pros, cons, and key clauses using a generative model."""
    if not document_text or "unsupported" in document_text.lower():
        return "Please upload a valid document first."
    
    analyzer = pipeline("text-generation", model="EleutherAI/gpt-neo-1.3B", device=device)
    
    prompt = f"""
    Based on the following legal agreement, provide a structured analysis.

    Example Agreement:
    This agreement outlines the duties, compensation, and termination clauses for a freelance developer's contract.
    
    Example Analysis:
    **Pros**
    * The compensation is clearly defined with a maximum cap.
    * The duties and scope of work are specified.
    * Transportation costs are covered.
    **Cons**
    * The client can terminate the contract at any time with only 30-day notice.
    * Overheard costs are non-reimbursable above a certain rate.
    **Key Clauses**
    * Duties: The consultant's specific responsibilities are outlined.
    * Compensation: The payment structure is a time-and-materials basis, with a not-to-exceed clause.
    * Early Termination: The client has the right to terminate at will with 30-day notice.
    
    ---
    
    Agreement:
    {document_text}
    
    Analysis:
    """
    
    try:
        result = analyzer(prompt, max_length=512, do_sample=True, temperature=0.7)
        analysis_text = result[0]['generated_text']
        
        analysis_start = analysis_text.find("Analysis:") + len("Analysis:")
        return analysis_text[analysis_start:].strip()
    except Exception as e:
        return f"An error occurred during analysis: {e}"

# --- Chatbot Functions ---
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
chatbot_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)

def chatbot_response(message, history):
    chat_history_str = ""
    for user_msg, bot_msg in history:
        chat_history_str += f"User: {user_msg}\nBot: {bot_msg}\n"
    
    chat_history_str += f"User: {message}\nBot:"
    
    try:
        response = chatbot_pipeline(
            chat_history_str, 
            max_length=50, 
            do_sample=True, 
            temperature=0.7, 
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
        generated_text = response[0]['generated_text']
        new_response = generated_text.split("Bot:")[-1].strip()
        return new_response
    except Exception as e:
        return f"An error occurred with the chatbot: {e}"

# --- Gradio UI Sections ---
def login_attempt(username, password):
    if username == "admin" and password == "lawai":
        return "Login Successful!"
    else:
        return "Login Failed. Incorrect credentials."

# Final CSS for the entire app.
custom_css = """
    .gradio-container {
        background: url("https://images.unsplash.com/photo-1558244673-c64a350162af?ixlib=rb-4.0.3&q=80&fm=jpg&crop=entropy&cs=tinysrgb") no-repeat center center/cover;
    }
"""

# HTML and CSS for the Home and Login pages
login_page_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <title>Login Page</title>
      <style>
        body {
          display: flex;
          justify-content: center;
          align-items: center;
          height: 100vh;
          background: rgba(0,0,0,0.5); /* Semi-transparent overlay to ensure readability */
          position: relative;
        }
        .login-container {
          background: rgba(0,0,0,0.7);
          backdrop-filter: blur(8px);
          padding: 30px;
          border-radius: 12px;
          box-shadow: 0 4px 20px rgba(0,0,0,0.5);
          width: 320px;
          color: white;
          text-align: center;
        }
        .login-container h2 {
          margin-bottom: 20px;
          color: #fff;
        }
        .input-group {
          margin-bottom: 15px;
          text-align: left;
        }
        .input-group label {
          font-size: 14px;
          color: #ddd;
        }
        .input-group input {
          width: 100%;
          padding: 10px;
          border: 1px solid rgba(255,255,255,0.4);
          border-radius: 8px;
          outline: none;
          background: rgba(255,255,255,0.15);
          color: white;
        }
        .input-group input::placeholder {
          color: #ccc;
        }
        .signup-link {
          margin-top: 15px;
          font-size: 14px;
          color: #ccc;
        }
        .signup-link a {
          color: #4caf50;
          text-decoration: none;
        }
      </style>
    </head>
    <body>
      <div class="login-container">
        <h2>Login</h2>
        <div class="input-group">
          <label>Email</label>
          <input type="email" id="email-input" placeholder="Enter your email" required>
        </div>
        <div class="input-group">
          <label>Password</label>
          <input type="password" id="password-input" placeholder="Enter your password" required>
        </div>
        <button id="login-button">Login</button>
        <p class="signup-link">Don’t have an account? <a href="#">Sign up</a></p>
      </div>
    </body>
    </html>
"""

home_page_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <title>Home Page</title>
      <style>
        * {
          margin: 0;
          padding: 0;
          box-sizing: border-box;
          font-family: Arial, sans-serif;
        }
        .navbar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding: 15px 50px;
          background: rgba(10, 25, 47, 0.85);
          backdrop-filter: blur(6px);
          color: #fff;
          position: sticky;
          top: 0;
        }
        .logo {
          font-size: 20px;
          font-weight: bold;
        }
        .nav-links {
          list-style: none;
          display: flex;
          gap: 20px;
        }
        .nav-links li a {
          text-decoration: none;
          color: white;
          font-weight: bold;
          transition: color 0.3s ease;
        }
        .nav-links li a:hover {
          color:#fbc02d;
        }
        .hero {
          height: 90vh;
          display: flex;
          flex-direction: column;
          justify-content:center; 
          align-items: flex-start;
          background: rgba(0,0,0,0.5); /* Semi-transparent overlay to ensure readability */
          text-align: left;
          padding-left: 50px;
          color:rgba(255, 255, 255, 0.9);
          position: relative;
        }
        .hero::before {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          width: 100%;
          height: 100%;
          background: rgba(0,0,0,0.4);
          z-index: 0;
        }
        .hero h1,
        .hero p {
          position: relative;
          z-index: 1;
        }
        .hero-content h1{
          font-size: 30px;
          margin-bottom: 20px;
        }
        .hero-content p{
          font-size: 20px;
        }
        button.submit {
          background: #fbc02d;
          color: #0a192f;
          font-size: 20px;
          font-weight: bold;
          padding: 16px 45px;
          border: none;
          border-radius: 12px;
          cursor: pointer;
          transition: background 0.3s ease, transform 0.2s ease;
          margin-top: 20px;
        }
      </style>
    </head>
    <body>
      <nav class="navbar">
        <div class="logo">Legal Lens</div>
        <ul class="nav-links">
          <li><a href="#">Home</a></li>
          <li><a href="#">About Us</a></li>
          <li><a href="#">Login</a></li>
          <li><a href="#">Sign Out</a></li>
        </ul>
      </nav>
      <section class="hero">
        <div class="hero-content">
          <h1>Simplifying Legal Documents for You</h1>
          <p>Clear pros, cons, and expert lawyer support — on demand.</p>
          <button id="get-started-button" class="submit">Get Started</button>
        </div>
      </section>
    </body>
    </html>
"""

# The main Gradio interface
with gr.Blocks(title="Legal Lens", css=custom_css) as demo:
    gr.Markdown("# <center>Legal Lens: Your Legal Document Assistant</center>")

    document_text_state = gr.State("")

    with gr.Tabs():
        
        with gr.TabItem("Home"):
            gr.HTML(home_page_html)

        with gr.TabItem("Login"):
            gr.HTML(login_page_html)
            
            gr.Markdown("Click on the 'Document Upload' tab to start the process.")

        with gr.TabItem("Document Upload"):
            gr.Markdown("### Upload your document to get started.")
            file_input = gr.File(label="Upload Legal Document (PDF or Image)")
            upload_button = gr.Button("Extract Text")
            extracted_text_output = gr.Textbox(label="Extracted Text Preview", interactive=False)
            upload_button.click(
                fn=get_legal_document_text,
                inputs=file_input,
                outputs=[extracted_text_output, document_text_state]
            )
            gr.Markdown("Note: You must click 'Extract Text' before proceeding to the other tabs.")

        with gr.TabItem("AI Analysis"):
            gr.Markdown("### Get a simplified analysis of your document.")
            analyze_button = gr.Button("Run Legal Lens Analysis")
            analysis_output = gr.Markdown(label="Document Analysis")
            analyze_button.click(
                fn=analyze_document,
                inputs=document_text_state,
                outputs=analysis_output
            )

        with gr.TabItem("Assistance Chatbot"):
            gr.Markdown("### Ask Legal Lens anything about your document or the analysis.")
            chatbot_interface = gr.ChatInterface(
                fn=chatbot_response,
                chatbot=gr.Chatbot(height=500, type="messages"),
                textbox=gr.Textbox(placeholder="Ask me a question..."),
                examples=["What are the risks?", "Explain the Early Termination clause."],
                title="Legal Lens Chatbot",
                type="messages"
            )

if __name__ == "__main__":
    demo.launch()