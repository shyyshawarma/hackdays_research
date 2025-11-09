import requests
from bs4 import BeautifulSoup

url = "http://www.wikicfp.com/cfp/"
response = requests.get(url)
if response.status_code == 200:
    soup = BeautifulSoup(response.text, "html.parser")
    text = soup.get_text(separator="\n", strip=True)

    with open("wikicfp_page_text.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("✅ Saved full page text to wikicfp_page_text.txt")
