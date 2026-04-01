from __future__ import annotations

from flask import Flask, render_template, request

from recommender import (
    build_profile_summary,
    build_user_profile,
    get_filter_options,
    recommend_content,
)


app = Flask(__name__)


def _default_form() -> dict[str, object]:
    return {
        "profile_name": "Aarav",
        "age_group": "18-24",
        "occupation": "Student builder",
        "discovery_goal": "Balanced exploration across work and entertainment",
        "favorite_domains": ["Video", "Music", "Podcast"],
        "favorite_genres": ["Technology", "Drama"],
        "favorite_moods": ["Inspiring", "Calm"],
        "preferred_language": "English",
        "preferred_duration": "medium",
        "query": "thoughtful stories, tech trends, and productivity",
    }


@app.route("/", methods=["GET", "POST"])
def home():
    options = get_filter_options()
    form_data = _default_form()
    recommendations = []
    profile_summary: list[str] = []
    result_meta = {"language_notice": None, "active_sources": [], "result_count": 0}

    if request.method == "POST":
        form_data = {
            "profile_name": request.form.get("profile_name", "Guest User"),
            "age_group": request.form.get("age_group", "18-24"),
            "occupation": request.form.get("occupation", "Student"),
            "discovery_goal": request.form.get("discovery_goal", "Balanced exploration"),
            "favorite_domains": request.form.getlist("favorite_domains"),
            "favorite_genres": request.form.getlist("favorite_genres"),
            "favorite_moods": request.form.getlist("favorite_moods"),
            "preferred_language": request.form.get("preferred_language", "English"),
            "preferred_duration": request.form.get("preferred_duration", "any"),
            "query": request.form.get("query", ""),
        }
        profile = build_user_profile(form_data)
        recommendations, result_meta = recommend_content(profile)
        profile_summary = build_profile_summary(profile)

    return render_template(
        "index.html",
        options=options,
        form_data=form_data,
        recommendations=recommendations,
        profile_summary=profile_summary,
        result_meta=result_meta,
    )


if __name__ == "__main__":
    app.run(debug=True)
