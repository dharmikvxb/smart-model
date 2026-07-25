import random
from pathlib import Path
from curl_cffi import requests

# ============================================================
# CONFIG
# ============================================================
from custom_model import predict , configure_model
BASE_URL = "https://itat.gov.in"
CASE_STATUS = f"{BASE_URL}/judicial/casestatus"
CAPTCHA_URL = f"{BASE_URL}/captcha/show"
CHECK_CAPTCHA_URL = f"{BASE_URL}/Ajax/checkCaptcha"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/150.0.0.0 Safari/537.36"
)
IMPERSONATIONS = [
    # Chrome
    "chrome99",
    "chrome100",
    "chrome101",
    "chrome104",
    "chrome107",
    "chrome110",
    "chrome116",
    "chrome119",
    "chrome120",
    "chrome123",
    "chrome124",
    "chrome131",
    "chrome133",
    "chrome136",

    # Edge
    "edge99",
    "edge101",
    "edge107",
    "edge110",
    "edge116",

    # Safari
    "safari15_3",
    "safari15_5",
    "safari17_0",
    "safari17_2",
    "safari18_0",
    "safari18_4",

    # Firefox
    "firefox109",
    "firefox117",
    "firefox120",
    "firefox123",
    "firefox135",
]
# ============================================================
# SESSION
# ============================================================

session = requests.Session(
    impersonate=random.choice(IMPERSONATIONS),
    timeout=30,verify=False
)

# ============================================================
# REQUEST 1
# GET /judicial/casestatus
# ============================================================

get_headers = {
    "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    "accept-language": "en-US,en;q=0.9",
    "priority": "u=0, i",
    "sec-ch-ua": '"Not;A=Brand";v="8", "Chromium";v="150", "Google Chrome";v="150"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "document",
    "sec-fetch-mode": "navigate",
    "sec-fetch-site": "none",
    "sec-fetch-user": "?1",
    "upgrade-insecure-requests": "1",
    "user-agent": USER_AGENT,
}

print("STEP 1 : Loading page...")

r = session.get(
    CASE_STATUS,
    headers=get_headers,
)

print("Status:", r.status_code)

csrf = session.cookies.get("csrf_cookie_name")

if not csrf:
    raise RuntimeError("csrf_cookie_name cookie not found.")

print("CSRF :", csrf)

# ============================================================
# REQUEST 2
# GET CAPTCHA IMAGE
# ============================================================

captcha_headers = {
    "accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    "accept-language": "en-US,en;q=0.9",
    "priority": "i",
    "referer": CASE_STATUS,
    "sec-ch-ua": '"Not;A=Brand";v="8", "Chromium";v="150", "Google Chrome";v="150"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "image",
    "sec-fetch-mode": "no-cors",
    "sec-fetch-site": "same-origin",
    "user-agent": USER_AGENT,
}

print("STEP 2 : Downloading captcha...")

r = session.get(
    CAPTCHA_URL,
    headers=captcha_headers,
)

print("Status:", r.status_code)

with open('captcha.png', 'wb') as f:
    f.write(r.content)

print(predict(r'C:\Users\dharmik.vadher\OneDrive\Desktop\Captcha_Model\captcha.png',model_name='itat'))
print("Captcha saved as captcha.png")

# ============================================================
# ENTER CAPTCHA
# ============================================================

captcha = input("Enter captcha: ").strip()

# ============================================================
# REQUEST 3
# VERIFY CAPTCHA
# ============================================================

verify_headers = {
    "accept": "*/*",
    "accept-language": "en-US,en;q=0.9",
    "content-type": "application/x-www-form-urlencoded",
    "origin": BASE_URL,
    "priority": "u=1, i",
    "referer": CASE_STATUS,
    "sec-ch-ua": '"Not;A=Brand";v="8", "Chromium";v="150", "Google Chrome";v="150"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
    "user-agent": USER_AGENT,
    "x-csrf-token": csrf,
}

print("STEP 3 : Verifying captcha...")

r = session.post(
    CHECK_CAPTCHA_URL,
    headers=verify_headers,
    data={
        "captcha": captcha
    },
)

print("Status:", r.status_code)
print("Captcha Response:", r.text)
