
import requests

S = requests.Session()
URL = "https://en.wikipedia.org/w/api.php"

# Step 1: Get login token
params1 = {
    "action": "query",
    "meta": "tokens",
    "type": "login",
    "format": "json"
}
R = S.get(url=URL, params=params1)
LOGIN_TOKEN = R.json()['query']['tokens']['logintoken']

# Step 2: Log in
login_data = {
    "action": "login",
    "lgname": "YOUR_USERNAME",
    "lgpassword": "YOUR_PASSWORD",
    "lgtoken": LOGIN_TOKEN,
    "format": "json"
}
S.post(URL, data=login_data)

# Step 3: Get CSRF token
params2 = {
    "action": "query",
    "meta": "tokens",
    "format": "json"
}
R = S.get(url=URL, params=params2)
CSRF_TOKEN = R.json()['query']['tokens']['csrftoken']

# Step 4: Create or edit a page
new_page = {
    "action": "edit",
    "title": "Sandbox:Automated_Page_Test",
    "text": "This page was created automatically using the API.",
    "token": CSRF_TOKEN,
    "format": "json"
}
response = S.post(URL, data=new_page)
print(response.json())
