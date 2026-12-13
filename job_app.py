"""Streamlit interface for direct JSearch job listings."""

import os
from urllib.parse import urlparse

import requests
import streamlit as st

from job import fetch_job_listings


POSTING_FILTERS = {
    "Today": "today",
    "Past 3 days": "3days",
    "This week": "week",
    "This month": "month",
    "Any time": "all",
}
EXPERIENCE_FILTERS = {
    "Any experience": None,
    "Fresher / no experience": "no_experience",
    "Under 3 years": "under_3_years_experience",
    "More than 3 years": "more_than_3_years_experience",
}
EDUCATION_FILTERS = {
    "Any education": (None, None),
    "No degree required": (None, "no_degree"),
    "High school": ("high school", None),
    "Associate degree": ("associate degree", None),
    "Bachelor's degree": ("bachelor's degree", None),
    "Master's degree": ("master's degree", None),
    "PhD": ("PhD", None),
}


st.set_page_config(page_title="AI Job Search")
st.title("Job Search")
st.caption("Search current job listings directly from JSearch.")

if not os.getenv("JSEARCH_API_KEY"):
    st.warning(
        "Add JSEARCH_API_KEY to the project's .env file before searching. "
        "Keep the key private."
    )

st.session_state.setdefault("job_listings", None)

with st.form("job_search_form"):
    role_query = st.text_input(
        "Job title or keywords",
        value="Python developer",
        placeholder="e.g. data analyst, machine learning engineer",
    )
    country_col, code_col = st.columns(2)
    with country_col:
        country = st.text_input("Country or region", value="India")
    with code_col:
        country_code = st.text_input(
            "ISO country code",
            value="in",
            max_chars=2,
            help="Use a two-letter code, such as in, us, or gb.",
        )
    city_col, state_col = st.columns(2)
    with city_col:
        city = st.text_input("City (optional)", placeholder="e.g. Bengaluru")
    with state_col:
        state = st.text_input("State or province (optional)")
    job_site = st.text_input(
        "Job site (optional)",
        placeholder="e.g. LinkedIn, Indeed",
        help="Search for listings published via this job site.",
    )
    remote_only = st.checkbox("Work from home / remote only")
    experience_col, education_col = st.columns(2)
    with experience_col:
        experience_label = st.selectbox(
            "Experience",
            options=list(EXPERIENCE_FILTERS),
        )
    with education_col:
        education_label = st.selectbox(
            "Education",
            options=list(EDUCATION_FILTERS),
        )
    posting_label = st.selectbox("Posted", options=list(POSTING_FILTERS))
    st.caption(
        "Experience, remote, and no-degree options use JSearch filters. "
        "City, state, job site, and degree level are added to the search "
        "keywords, so those matches may be approximate."
    )
    submitted = st.form_submit_button("Search jobs", type="primary")

if submitted:
    st.session_state.job_listings = None
    normalized_code = country_code.strip().lower()

    if not role_query.strip():
        st.error("Enter a job title or search keyword.")
    elif not country.strip():
        st.error("Enter a country or region.")
    elif (
        len(normalized_code) != 2
        or not normalized_code.isascii()
        or not normalized_code.isalpha()
    ):
        st.error("Enter a valid two-letter ISO country code.")
    else:
        try:
            location_parts = [
                value.strip()
                for value in (city, state, country)
                if value.strip()
            ]
            query_parts = [f"{role_query.strip()} jobs"]
            if location_parts:
                query_parts.append(f"in {', '.join(location_parts)}")

            education_phrase, education_requirement = EDUCATION_FILTERS[
                education_label
            ]
            if education_phrase:
                query_parts.append(education_phrase)
            if job_site.strip():
                query_parts.append(f"via {job_site.strip()}")

            job_requirements = []
            experience_requirement = EXPERIENCE_FILTERS[experience_label]
            if experience_requirement:
                job_requirements.append(experience_requirement)
            if education_requirement:
                job_requirements.append(education_requirement)

            with st.spinner("Searching current listings..."):
                st.session_state.job_listings = fetch_job_listings(
                    query=" ".join(query_parts),
                    country=normalized_code,
                    date_posted=POSTING_FILTERS[posting_label],
                    work_from_home=remote_only,
                    job_requirements=job_requirements or None,
                )
        except (requests.RequestException, RuntimeError, ValueError) as error:
            st.error(f"Job search failed: {error}")

if st.session_state.job_listings is not None:
    if not st.session_state.job_listings:
        st.info("No listings were returned. Try a broader title or date range.")
    else:
        st.subheader(f"{len(st.session_state.job_listings)} matching jobs")
        for listing in st.session_state.job_listings:
            with st.container(border=True):
                title = listing.get("job_title")
                company = listing.get("employer_name")
                location = listing.get("job_location")
                if not location:
                    location = ", ".join(
                        str(listing[field])
                        for field in ("job_city", "job_state", "job_country")
                        if listing.get(field)
                    )

                st.markdown(
                    f"**{title if isinstance(title, str) else 'Untitled job'}**"
                )
                st.write(
                    f"Company: {company if isinstance(company, str) and company else 'Not provided'}"
                )
                st.write(
                    f"Location: {location if isinstance(location, str) and location else 'Not provided'}"
                )

                details = []
                for label, field in (
                    ("Type", "job_employment_type"),
                    ("Posted", "job_posted_at"),
                ):
                    value = listing.get(field)
                    if value:
                        details.append(f"{label}: {value}")
                if listing.get("job_is_remote"):
                    details.append("Remote")
                if details:
                    st.caption(" | ".join(details))

                salary_parts = [
                    str(listing[field])
                    for field in ("job_min_salary", "job_max_salary")
                    if listing.get(field) is not None
                ]
                if salary_parts:
                    salary = " - ".join(salary_parts)
                    period = listing.get("job_salary_period")
                    st.write(
                        f"Salary: {salary}"
                        + (f" ({period})" if isinstance(period, str) else "")
                    )

                description = listing.get("job_description")
                if isinstance(description, str) and description:
                    st.text(description)

                apply_link = listing.get("job_apply_link")
                if (
                    isinstance(apply_link, str)
                    and urlparse(apply_link).scheme in {"http", "https"}
                ):
                    st.link_button("Apply", apply_link)
