# main.py

from transformers import pipeline

def get_legal_document_text():
    """This function simulates the text extraction from a legal document
    by returning a hardcoded string."""
    
    document_text = """
    AGREEMENT between XYZ CONSULTING ("CONSULTANT") and ABC COMMISSION ("COMMISSION").

    1. DUTIES: CONSULTANT will provide services as specified in Exhibit A. Key personnel are designated to perform the services.

    2. COMPENSATION: COMMISSION will pay CONSULTANT for time and materials, not to exceed $50,000. Consultant will not be reimbursed for overhead costs exceeding the rate in Exhibit B. Transportation costs will not exceed U.S. General Service Administration rates.

    3. EARLY TERMINATION: COMMISSION can terminate this Agreement with thirty-day (30-day) written notice. COMMISSION will pay CONSULTANT for all allowable costs incurred up to the termination date. After this payment, CONSULTANT will have no further claims.
    """
    return document_text

def analyze_for_pros_cons(text):
    """Analyzes text to extract pros, cons, and key takeaways using a generative model."""
    if not text:
        return "No text to analyze."
    
    analyzer = pipeline("text-generation", model="EleutherAI/gpt-neo-1.3B")
    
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
    {text}
    
    Analysis:
    """
    
    try:
        result = analyzer(prompt, max_length=512, do_sample=True, temperature=0.7)
        analysis_text = result[0]['generated_text']
        
        analysis_start = analysis_text.find("Analysis:") + len("Analysis:")
        return analysis_text[analysis_start:].strip()
    except Exception as e:
        return f"An error occurred during analysis: {e}"

def main():
    """Main function to run the LAW AI bot."""
    print("Welcome to Legal Lens!")
    print("Your legal document simplification assistant.")
    print("---------------------------------------------")

    print("\n[INFO]: Using a hardcoded legal document sample.")
    
    extracted_text = get_legal_document_text()
    
    if extracted_text:
        print("\n[INFO]: Analyzing the text for pros, cons, and key clauses...")
        structured_analysis = analyze_for_pros_cons(extracted_text)
        
        print("\n--- Document Analysis (by Legal Lens) ---")
        print(structured_analysis)
    else:
        print("\n[ERROR]: No text to process. The document is empty.")

if __name__ == '__main__':
    main()
