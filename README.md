# Text-to-SQL Agentic AI Application

An intelligent agent that converts natural language questions into SQL queries using LangChain, LangGraph, and Google's Gemini AI. The application provides a Streamlit interface for easy interaction with databases.

## Features

- 🧠 **Agentic AI**: Uses LangGraph to create a multi-step reasoning workflow
- 🗣️ **Natural Language Processing**: Converts English questions to SQL queries using Google's Gemini AI
- 📊 **Data Visualization**: Automatically generates charts and graphs from query results
- 🎨 **Streamlit UI**: Clean, modern interface with configuration sidebar and result visualization
- 🔒 **Safe Execution**: Prevents destructive SQL operations

## Prerequisites

- Python 3.8+
- Google Gemini API key (get one from [Google AI Studio](https://aistudio.google.com/))
- Database connection (SQLite, MySQL, PostgreSQL, etc.)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd text2sql
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   - Rename `.env.example` to `.env`
   - Add your Gemini API key to the `.env` file

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. In the Streamlit interface:
   - Enter your database URI in the sidebar
   - Enter your Gemini API key
   - Optionally create a sample database with the "Create Sample SQLite DB" button
   - Enter a natural language question about your data
   - Click "Run Analysis" to see the results

## Example Questions

- "How many products are in each category?"
- "What are the top 5 most expensive products?"
- "Show me customers from New York"
- "What was the total revenue last month?"

## Architecture

The application uses a LangGraph workflow with the following nodes:

1. **Schema Retrieval**: Gets database schema information
2. **SQL Generation**: Converts natural language to SQL using Gemini AI
3. **SQL Execution**: Runs the generated query against the database
4. **Visualization**: Determines the best visualization type and generates charts

## Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **AI/ML**: [LangChain](https://www.langchain.com/), [LangGraph](https://langchain-ai.github.io/langgraph/), [Google Gemini](https://ai.google.dev/)
- **Database**: [SQLAlchemy](https://www.sqlalchemy.org/), [LangChain SQLDatabase](https://python.langchain.com/docs/integrations/tools/sql_database/)
- **Visualization**: [Plotly](https://plotly.com/python/), [Pandas](https://pandas.pydata.org/)

## Safety Features

- Prevents destructive SQL operations (DROP, DELETE, etc.)
- Validates database connections before execution
- Sanitizes user inputs
- Error handling and user feedback

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.