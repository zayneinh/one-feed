# OneFeed

OneFeed is a cross-domain recommendation platform built in Python for a hackathon. It combines recommendations across movies, music, podcasts, news, and videos in a single interface.

- Name: Ashutosh Sisodiya
- Roll Number: 25CS60R08

## Features

- Cross-domain content recommendations
- Live/public data source integration
- Language-aware recommendations
- Interactive onboarding flow
- Like, skip, save, and details actions
- Light and dark theme toggle

## Tech Stack

- Python
- Flask
- HTML
- CSS
- JavaScript
- scikit-learn

## Run the Project

```bash
source venv/bin/activate
python app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

## Project Structure

```text
app.py
recommender.py
templates/
static/
data/
requirements.txt
```

## Note

The project uses live/public sources when available and uses local fallback data only if needed.
