# Design Document

## Project Title

OneFeed: Cross-Domain Recommendation Platform


- Name: Ashutosh Sisodiya
- Roll Number: 25CS60R08

## Objective

The goal of this project is to build a unified recommendation platform that suggests content from multiple domains such as movies, music, podcasts, news, and videos in a single system.

## Problem Statement

Users usually consume content on different platforms. Each platform recommends content only inside its own ecosystem. This creates fragmented discovery and makes it difficult for users to find relevant content across domains.

## Proposed Solution

OneFeed creates a single recommendation interface where user preferences are collected once and then used to generate recommendations across multiple content types.

## Main Components

### 1. User Onboarding

- Select interest tags
- Select preferred formats
- Choose language
- Provide free-text preferences

### 2. Recommendation Engine

- Uses user-selected domains, genres, moods, and language
- Fetches content from live/public sources
- Scores and ranks items based on relevance
- Generates match percentage and explanation for each card

### 3. Feed Interface

- Shows recommendation cards
- Displays why the item was recommended
- Supports like, skip, save, and details actions
- Includes show more functionality for additional recommendations

## Data Sources

The project uses a mix of:

- Public live sources
- Optional API-based sources
- Local fallback dataset when live data is unavailable

## Technology Used

- Python for backend logic
- Flask for web app routing
- HTML/CSS/JavaScript for frontend
- scikit-learn for similarity-based scoring

## Design Decisions

- Python was chosen because it is fast to build with in a hackathon
- Flask was used to keep the project lightweight
- The UI was designed to be simple and interactive
- A theme toggle was added for better usability
- Fallback data was kept to ensure the demo does not fail

## Expected Outcome

The final system provides a user-friendly cross-domain recommendation experience that is simple to demonstrate and practical for hackathon evaluation.
