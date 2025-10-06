import subprocess
import sys

def main():
    """Main entry point for the Text-to-SQL application."""
    print("Starting Text-to-SQL Agentic AI Application...")
    try:
        # Run the Streamlit app
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\nApplication stopped by user.")
    except Exception as e:
        print(f"Error running the application: {e}")

if __name__ == "__main__":
    main()
