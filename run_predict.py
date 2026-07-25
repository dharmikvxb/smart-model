from custom_model import predict
# import os
# from main_model import predict
# image_path = r"\\192.168.1.20\DataGators\Temp\Abhishek\photos\1011.png"
# if os.path.exists(image_path):
#     result = predict(image_path)
#     print("--- Prediction Test ---")
#     print(f"File: {image_path}")
#     print(f"Result: {result}")
# else:
#     print(f"Error: Could not find image at {image_path}")


import random
import re
import shutil
import time
import threading
import urllib3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from curl_cffi import requests
from PIL import Image
from google import genai


# ============================================================
# CONFIG
# ============================================================

BASE_URL = "https://itat.gov.in"
CASE_STATUS = f"{BASE_URL}/judicial/casestatus"
CAPTCHA_URL = f"{BASE_URL}/captcha/show"
CHECK_CAPTCHA_URL = f"{BASE_URL}/Ajax/checkCaptcha"

DATASET_DIR = Path(
        r"C:\Users\dharmik.vadher\OneDrive\Desktop\Captcha_Model\datasets\itat_dataset"
        )

DATASET_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/150.0.0.0 Safari/537.36"
)

IMPERSONATIONS = [
        "chrome136",
        "chrome131",
        ]
TOTAL_CAPTCHA = 100000
MAX_THREADS = 1
# random delay range
MIN_SLEEP = 10
MAX_SLEEP = 20

# Suppress SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============================================================
# GEMINI
# ============================================================
def read_captcha(image_path):
    text = predict(image_path , model_name='itat')
    return text[:6]



# ============================================================
# SESSION CREATOR
# ============================================================

def create_session():
    return requests.Session(
            impersonate=random.choice(IMPERSONATIONS),
            timeout=30,
            verify=False
            )



# ============================================================
# SINGLE CAPTCHA PROCESS
# ============================================================

def process_captcha(session, index, temp_dir):
    print(f"\n[{index}/{TOTAL_CAPTCHA}] Loading page...")

    headers = {
            "user-agent": USER_AGENT,
            "accept"    : "text/html,application/xhtml+xml",
            }

    r = session.get(
            CASE_STATUS,
            headers=headers
            )

    if r.status_code != 200:
        raise Exception(f"Page failed {r.status_code}")

    csrf = session.cookies.get("csrf_cookie_name")

    if not csrf:
        # Try extracting from response text if not in cookies
        csrf_match = re.search(r'name="csrf_token" value="([^"]+)"', r.text)
        if csrf_match:
            csrf = csrf_match.group(1)
        else:
            raise Exception("CSRF token missing")

    # -----------------------------
    # Download captcha
    # -----------------------------

    captcha_file = temp_dir / f"captcha_{index}_{random.randint(1000, 9999)}.png"

    captcha_headers = {
            "user-agent": USER_AGENT,
            "referer"   : CASE_STATUS,
            "accept"    : "image/*",
            }

    r = session.get(
            CAPTCHA_URL,
            headers=captcha_headers
            )
    captcha_file.write_bytes(r.content)

    # -----------------------------
    # OCR
    # -----------------------------

    try:
        captcha_text = read_captcha(captcha_file)
        print(f"OCR: {captcha_text}")

        if len(captcha_text) != 6:
            return False, "Invalid length"

        # -----------------------------
        # Verify captcha
        # -----------------------------

        verify_headers = {
                "accept"      : "*/*",
                "content-type": "application/x-www-form-urlencoded",
                "origin"      : BASE_URL,
                "referer"     : CASE_STATUS,
                "user-agent"  : USER_AGENT,
                "x-csrf-token": csrf,
                }

        r = session.post(
                CHECK_CAPTCHA_URL,
                headers=verify_headers,
                data={"captcha": captcha_text}
                )

        print(f"Response: {r.text}")

        try:
            result = r.json()
        except:
            result = {}

        if result.get("rslt") == "true":
            filename = DATASET_DIR / f"{captcha_text}.png"

            # avoid overwrite
            count = 1
            base_name = captcha_text
            while filename.exists():
                filename = DATASET_DIR / f"{base_name}_{count}.png"
                count += 1

            shutil.move(str(captcha_file), str(filename))
            print(f"Saved: {filename}")
            return True, "Success"
        else:
            print("Captcha rejected")
            return False, "Rejected"

    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" not in err and "429" not in err:
            raise

        m = re.search(r"Please retry in\s+([\d.]+)s", err)
        if m:
            delay = float(m.group(1))
        else:
            m = re.search(r"'retryDelay':\s*'([\d.]+)s'", err)
            delay = float(m.group(1)) if m else 30

        print(f"429 received. Waiting {delay:.2f}s")
        time.sleep(delay)

    finally:
        # Cleanup temp file
        if captcha_file.exists():
            captcha_file.unlink(missing_ok=True)



# ============================================================
# WORKER FUNCTION
# ============================================================

def worker(index, temp_dir, stats_lock, stats):
    session = create_session()

    try:
        result, msg = process_captcha(session, index, temp_dir)

        # Update stats thread-safely
        with stats_lock:
            if result:
                stats['success'] += 1
            else:
                stats['failed'] += 1

        # Random sleep per thread
        sleep_time = random.uniform(MIN_SLEEP, MAX_SLEEP)
        print(f"[{index}] Sleeping {sleep_time:.2f}s ({msg})")
        time.sleep(sleep_time)

        return result

    except Exception as e:
        print(f"[{index}] Error: {e}")
        with stats_lock:
            stats['failed'] += 1
        return False

    finally:
        session.close()



# ============================================================
# MAIN
# ============================================================

def main():
    stats = {'success': 0, 'failed': 0}
    stats_lock = threading.Lock()

    # Create temp directory for this run
    temp_dir = Path("temp_captchas")
    temp_dir.mkdir(exist_ok=True)

    try:
        with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
            futures = [
                    executor.submit(worker, i, temp_dir, stats_lock, stats)
                    for i in range(1, TOTAL_CAPTCHA + 1)
                    ]

            # Wait for all to complete
            for future in as_completed(futures):
                future.result()  # This will raise exceptions if any occurred

    finally:
        # Cleanup temp directory
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
    print("\n====================")
    print("Completed")
    print(f"Success: {stats['success']}")
    print(f"Failed: {stats['failed']}")
    print("====================")

if __name__ == "__main__":
    main()