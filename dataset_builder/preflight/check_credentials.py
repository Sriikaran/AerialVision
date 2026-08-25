import os
from dotenv import load_dotenv

def run_credentials_check():
    """
    Checks if required API keys are available in the environment.
    """
    load_dotenv()
    
    missing = []
    
    # Kaggle
    kaggle_token = os.environ.get('KAGGLE_API_TOKEN')
    kaggle_user = os.environ.get('KAGGLE_USERNAME')
    kaggle_key = os.environ.get('KAGGLE_KEY')
    
    if not kaggle_token and not (kaggle_user and kaggle_key):
        missing.append("KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY)")
        
    # Roboflow
    roboflow_key = os.environ.get('ROBOFLOW_API_KEY')
    if not roboflow_key:
        missing.append("ROBOFLOW_API_KEY")
        
    return {
        "pass": len(missing) == 0,
        "missing": missing
    }
