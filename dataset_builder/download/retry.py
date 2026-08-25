import time
import requests

def execute_with_retries(func, max_retries=5, initial_backoff=5, *args, **kwargs):
    """
    Executes a function with exponential backoff for network/rate-limit errors.
    """
    retries = 0
    backoff = initial_backoff
    
    while retries <= max_retries:
        try:
            return func(*args, **kwargs)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError, ValueError) as e:
            # Kaggle API raises ValueError("Downloaded file size (...) does not match expected size (...)") when interrupted
            print(f"  [RETRY] Network/Size mismatch error: {str(e)}.")
            if retries == max_retries:
                raise Exception(f"Max retries ({max_retries}) reached for network errors.")
            print(f"  Waiting {backoff} seconds before retry {retries + 1}/{max_retries}...")
            time.sleep(backoff)
            retries += 1
            backoff *= 2
        except requests.exceptions.HTTPError as e:
            status_code = getattr(e.response, 'status_code', None)
            print(f"  [RETRY] HTTP Error encountered. Status code: {status_code}. Error: {str(e)}")
            if retries == max_retries:
                raise Exception(f"Max retries ({max_retries}) reached for HTTP errors.")
            rate_limit_backoff = backoff * 4 if status_code in [429, 403] else backoff
            print(f"  Waiting {rate_limit_backoff} seconds before retry {retries + 1}/{max_retries}...")
            time.sleep(rate_limit_backoff)
            retries += 1
            backoff *= 2
        except OSError as e:
            # e.g., Insufficient disk space (errno 28 ENOSPC)
            if e.errno == 28:
                print("  [FATAL] Insufficient disk space!")
                raise e
            # Log other OSErrors but retry
            print(f"  [RETRY] OS Error: {str(e)}.")
            if retries == max_retries:
                raise e
            time.sleep(backoff)
            retries += 1
            backoff *= 2
