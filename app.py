import streamlit as st
import pandas as pd
import plotly.express as px
import asyncio
from typing import Dict, Any, List, Optional
import sqlite3
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangChain and LangGraph imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities.sql_database import SQLDatabase
from langchain.chains import create_sql_query_chain
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# LangGraph imports
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

# Define the state schema
class GraphState(TypedDict):
    question: str
    db_uri: str
    api_key: str
    schema_info: str
    generated_sql: str
    sql_results: List[Dict]
    visualization_type: str
    chart_data: Optional[pd.DataFrame]
    error: Optional[str]

# Node functions for the graph
def get_schema_info(state: GraphState) -> GraphState:
    """Get database schema information"""
    try:
        db = SQLDatabase.from_uri(state["db_uri"])
        schema_info = db.get_table_info()
        return {**state, "schema_info": schema_info}
    except Exception as e:
        return {**state, "error": f"Error getting schema: {str(e)}"}

def clean_sql_query(sql_query: str) -> str:
    """Clean and parse the SQL query to remove any extraneous text or formatting."""
    if not sql_query:
        return ""
    
    # Convert to string if it's not already
    sql_str = str(sql_query)
    
    # Remove markdown code blocks
    if "```" in sql_str:
        # Extract content between code blocks
        parts = sql_str.split("```")
        if len(parts) >= 3:
            sql_str = parts[1]  # Take the content between first and second ```
            # Remove language identifier if present
            if sql_str.startswith("sql"):
                sql_str = sql_str[3:].strip()
            elif sql_str.startswith("mysql"):
                sql_str = sql_str[5:].strip()
        else:
            # If we can't parse properly, just remove all ``` markers
            sql_str = sql_str.replace("```", "").strip()
    
    # Remove common prefixes
    prefixes_to_remove = ["SQLQuery:", "sql", "mysql"]
    for prefix in prefixes_to_remove:
        if sql_str.lower().startswith(prefix):
            sql_str = sql_str[len(prefix):].strip()
    
    # Remove extra whitespace and newlines
    sql_str = " ".join(sql_str.split())
    
    # Remove any trailing or leading special characters
    sql_str = sql_str.strip("; \n\r\t")
    
    return sql_str

def generate_sql(state: GraphState) -> GraphState:
    """Generate SQL query from natural language question"""
    try:
        # Initialize the LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=state["api_key"],
            temperature=0
        )
        
        # Create SQL chain
        db = SQLDatabase.from_uri(state["db_uri"])
        sql_chain = create_sql_query_chain(llm, db)
        
        # Generate SQL
        generated_sql = sql_chain.invoke({"question": state["question"]})
        
        # Clean up the generated SQL
        if isinstance(generated_sql, dict) and "query" in generated_sql:
            generated_sql = generated_sql["query"]
        
        # Ensure we have a valid SQL query
        if not generated_sql or str(generated_sql).strip() == "":
            return {**state, "error": "Generated SQL query is empty"}
            
        # Clean the SQL query using our parser approach
        clean_sql = clean_sql_query(generated_sql)
            
        return {**state, "generated_sql": clean_sql}
    except Exception as e:
        return {**state, "error": f"Error generating SQL: {str(e)}"}

def execute_sql(state: GraphState) -> GraphState:
    """Execute the generated SQL query"""
    try:
        if not state["generated_sql"] or state["generated_sql"].strip() == "":
            return {**state, "error": "No SQL query to execute"}
            
        # Clean the SQL query before execution
        clean_sql = clean_sql_query(state["generated_sql"])
        
        db = SQLDatabase.from_uri(state["db_uri"])
        result = db.run(clean_sql)
        
        # Convert result to list of dictionaries
        if isinstance(result, str):
            # Handle string results
            if result.strip() == "":
                return {**state, "sql_results": []}
            # Parse the string result into a list of dicts
            lines = result.strip().split('\n')
            if len(lines) > 1:
                # Try to parse structured output
                headers = lines[0].split('|')
                headers = [h.strip() for h in headers if h.strip()]
                rows = []
                for line in lines[2:]:  # Skip separator line
                    if line.strip() and not line.startswith('+'):  # Skip separator lines
                        values = line.split('|')
                        values = [v.strip() for v in values if v.strip()]
                        if len(values) == len(headers):
                            row = dict(zip(headers, values))
                            rows.append(row)
                return {**state, "sql_results": rows}
            else:
                return {**state, "sql_results": [{"result": result}]}
        else:
            return {**state, "sql_results": result if result else []}
    except Exception as e:
        return {**state, "error": f"Error executing SQL: {str(e)}"}

def determine_visualization(state: GraphState) -> GraphState:
    """Determine the best visualization type based on data"""
    try:
        results = state["sql_results"]
        if not results:
            return {**state, "visualization_type": "none"}
            
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(results)
        state["chart_data"] = df
        
        # Simple logic to determine visualization type
        if len(df.columns) == 1:
            visualization_type = "pie"  # Single column data
        elif len(df) == 1:
            visualization_type = "bar"  # Single row data
        elif len(df.columns) >= 2 and len(df) > 1:
            # Check if we have numeric data for plotting
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) >= 2:
                visualization_type = "scatter"
            elif len(numeric_cols) >= 1:
                visualization_type = "bar"
            else:
                visualization_type = "table"
        else:
            visualization_type = "table"
            
        return {**state, "visualization_type": visualization_type}
    except Exception as e:
        return {**state, "error": f"Error determining visualization: {str(e)}"}

def create_graph():
    """Create the LangGraph workflow"""
    # Initialize the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("get_schema", get_schema_info)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("execute_sql", execute_sql)
    workflow.add_node("determine_visualization", determine_visualization)
    
    # Add edges
    workflow.add_edge("get_schema", "generate_sql")
    workflow.add_edge("generate_sql", "execute_sql")
    workflow.add_edge("execute_sql", "determine_visualization")
    workflow.add_edge("determine_visualization", END)
    
    # Set entry point
    workflow.set_entry_point("get_schema")
    
    # Compile the graph
    app = workflow.compile()
    
    return app

# Streamlit UI
st.set_page_config(page_title="Text-to-SQL Agent", layout="wide")
st.title("🧠 Text-to-SQL Agentic AI")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    db_uri = st.text_input("Database URI", placeholder="sqlite:///example.db")
    api_key = st.text_input("Gemini API Key", type="password")
    
    # Sample database creation option
    st.subheader("Sample Database")
    if st.button("Create Sample SQLite DB", key="create_sample_db"):
        # Create a sample SQLite database
        conn = sqlite3.connect("sample.db")
        cursor = conn.cursor()
        
        # Create sample tables
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        )
        """)
        
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            city TEXT NOT NULL
        )
        """)
        
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            order_date DATE,
            FOREIGN KEY (customer_id) REFERENCES customers (id),
            FOREIGN KEY (product_id) REFERENCES products (id)
        )
        """)
        
        # Insert sample data
        products_data = [
            (1, "Laptop", "Electronics", 999.99, 50),
            (2, "Mouse", "Electronics", 29.99, 200),
            (3, "Keyboard", "Electronics", 79.99, 150),
            (4, "Monitor", "Electronics", 299.99, 75),
            (5, "Chair", "Furniture", 199.99, 30)
        ]
        
        customers_data = [
            (1, "John Doe", "john@example.com", "New York"),
            (2, "Jane Smith", "jane@example.com", "Los Angeles"),
            (3, "Bob Johnson", "bob@example.com", "Chicago"),
            (4, "Alice Brown", "alice@example.com", "Houston")
        ]
        
        orders_data = [
            (1, 1, 1, 1, "2023-01-15"),
            (2, 2, 2, 2, "2023-01-16"),
            (3, 3, 3, 1, "2023-01-17"),
            (4, 1, 4, 2, "2023-01-18"),
            (5, 2, 1, 1, "2023-01-19")
        ]
        
        cursor.executemany("INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?)", products_data)
        cursor.executemany("INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?)", customers_data)
        cursor.executemany("INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?)", orders_data)
        
        conn.commit()
        conn.close()
        st.success("Sample database created! URI: sqlite:///sample.db")

# Main content area
st.subheader("Ask Questions About Your Data")

# Question input
question = st.text_input("Enter your question:", placeholder="e.g., How many products are in each category?")

# Process button - only one button now
if st.button("Run Analysis", type="primary", key="run_analysis"):
    if not question:
        st.warning("Please enter a question.")
    elif not db_uri:
        st.warning("Please enter a database URI.")
    elif not api_key:
        st.warning("Please enter your Gemini API key.")
    else:
        with st.spinner("Processing your request..."):
            try:
                # Create the graph
                app = create_graph()
                
                # Initial state
                initial_state = GraphState(
                    question=question,
                    db_uri=db_uri,
                    api_key=api_key,
                    schema_info="",
                    generated_sql="",
                    sql_results=[],
                    visualization_type="",
                    chart_data=None,
                    error=None
                )
                
                # Run the graph
                final_state = app.invoke(initial_state)
                
                # Display results
                if final_state.get("error"):
                    st.error(f"Error: {final_state['error']}")
                else:
                    # Display generated SQL
                    st.subheader("Generated SQL Query")
                    st.code(final_state["generated_sql"], language="sql")
                    
                    # Display results
                    st.subheader("Query Results")
                    results = final_state["sql_results"]
                    if results:
                        df = pd.DataFrame(results)
                        st.dataframe(df, use_container_width=True)
                        
                        # Visualization
                        st.subheader("Visualization")
                        viz_type = final_state["visualization_type"]
                        chart_data = final_state["chart_data"]
                        
                        if chart_data is not None and not chart_data.empty:
                            # Allow user to select visualization type
                            viz_options = ["Auto", "Bar Chart", "Line Chart", "Scatter Plot", "Pie Chart", "Table Only"]
                            selected_viz = st.selectbox("Choose visualization type:", viz_options, index=0, key="viz_selector")
                            
                            # Override auto selection if user selects something specific
                            if selected_viz != "Auto":
                                viz_map = {
                                    "Bar Chart": "bar",
                                    "Line Chart": "line",
                                    "Scatter Plot": "scatter",
                                    "Pie Chart": "pie",
                                    "Table Only": "none"
                                }
                                viz_type = viz_map.get(selected_viz, viz_type)
                            
                            # Create visualization based on type
                            if viz_type == "bar" and len(chart_data.columns) >= 2:
                                x_col = chart_data.columns[0]
                                y_col = chart_data.columns[1] if len(chart_data.columns) > 1 else chart_data.columns[0]
                                
                                # Try to convert y-axis to numeric if possible
                                try:
                                    chart_data[y_col] = pd.to_numeric(chart_data[y_col])
                                    fig = px.bar(chart_data, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                                    st.plotly_chart(fig, use_container_width=True)
                                except:
                                    st.info("Cannot create bar chart with current data. Showing table instead.")
                                    st.dataframe(chart_data, use_container_width=True)
                                    
                            elif viz_type == "line" and len(chart_data.columns) >= 2:
                                x_col = chart_data.columns[0]
                                y_col = chart_data.columns[1] if len(chart_data.columns) > 1 else chart_data.columns[0]
                                
                                try:
                                    chart_data[y_col] = pd.to_numeric(chart_data[y_col])
                                    fig = px.line(chart_data, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                                    st.plotly_chart(fig, use_container_width=True)
                                except:
                                    st.info("Cannot create line chart with current data. Showing table instead.")
                                    st.dataframe(chart_data, use_container_width=True)
                                    
                            elif viz_type == "scatter" and len(chart_data.columns) >= 2:
                                x_col = chart_data.columns[0]
                                y_col = chart_data.columns[1] if len(chart_data.columns) > 1 else chart_data.columns[0]
                                
                                try:
                                    chart_data[x_col] = pd.to_numeric(chart_data[x_col])
                                    chart_data[y_col] = pd.to_numeric(chart_data[y_col])
                                    fig = px.scatter(chart_data, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
                                    st.plotly_chart(fig, use_container_width=True)
                                except:
                                    st.info("Cannot create scatter plot with current data. Showing table instead.")
                                    st.dataframe(chart_data, use_container_width=True)
                                    
                            elif viz_type == "pie" and len(chart_data.columns) >= 1:
                                col = chart_data.columns[0]
                                if len(chart_data.columns) > 1:
                                    values_col = chart_data.columns[1]
                                    try:
                                        chart_data[values_col] = pd.to_numeric(chart_data[values_col])
                                        fig = px.pie(chart_data, names=col, values=values_col, title=f"Distribution of {values_col} by {col}")
                                        st.plotly_chart(fig, use_container_width=True)
                                    except:
                                        fig = px.pie(chart_data, names=col, title=f"Distribution of {col}")
                                        st.plotly_chart(fig, use_container_width=True)
                                else:
                                    fig = px.pie(chart_data, names=col, title=f"Distribution of {col}")
                                    st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.dataframe(chart_data, use_container_width=True)
                        else:
                            st.dataframe(df, use_container_width=True)
                    else:
                        st.info("Query executed successfully but returned no results.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

# Example questions
st.info("""
### Example Questions:
- "How many products are in each category?"
- "What are the top 5 most expensive products?"
- "Show me customers from New York"
- "What was the total revenue last month?"
""")