import os
import time
import requests

url = "https://bsis.bsmou.org/public/captcha.php"
os.makedirs(fr"D:\Datasets\bsmou", exist_ok=True)
for i in range(1001 , 10000):
    img = requests.get(url).content
    with open(rf"D:\Datasets\bsmou\{i:04}.png", "wb") as f:
        f.write(img)
    print(i + 1)
    # time.sleep(0.5)  # optional delay