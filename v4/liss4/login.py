"""Run this YOURSELF:  python login.py
Asks for your Bhoonidhi user id and password (password is hidden, never saved).
Saves only the session tokens to token.json so search.py can use them (they expire in ~20 min; refresh token lasts longer)."""
import json, getpass, os, requests
uid = input('Bhoonidhi user id: ').strip()
pw = getpass.getpass('Bhoonidhi password (hidden): ')
r = requests.post('https://bhoonidhi-api.nrsc.gov.in/auth/token', json={'userId': uid, 'password': pw, 'grant_type': 'password'}, timeout=60)
print('status', r.status_code)
if r.ok:
    t = r.json(); t['userId'] = uid
    json.dump(t, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'token.json'), 'w'))
    print('Logged in. token.json saved. Tell Claude "login done".')
else:
    print(r.text[:300])
