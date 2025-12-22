# LangChain Streamlit Project

A Streamlit app for LangChain document processing and question-answering.

## Setup & Run

1. Clone the repository

git clone https://github.com/Wali52/LangChain.git
cd LangChain/langchain-project

2. Create a virtual environment
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python -m venv venv
source venv/bin/activate

3. Install dependencies
pip install -r requirements.txt

4. Setup environment variables
Create a .env file in langchain-project with your keys.

Example:
GOOGLE_API_KEY=your_google_api_key_here

5. Run the Streamlit app
streamlit run app.py
