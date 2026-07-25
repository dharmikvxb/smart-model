import os, random
from curl_cffi import requests

os.makedirs(r"D:\Datasets\itat", exist_ok=True)

url = "https://itat.gov.in/captcha/show"
pool = ["chrome", "chrome120", "chrome131", "edge", "safari"]

s = requests.Session()

for i in range(101, 301):
    while True:
        try:
            r = s.get(
                url,
                impersonate=random.choice(pool),
                verify=False,
                timeout=20
            )

            if r.status_code == 200 and len(r.content) > 1000:
                with open(fr"D:\Datasets\itat\{i:03d}.png", "wb") as f:
                    f.write(r.content)

                print(i)
                break

        except Exception as e:
            print("Retry", i, e)