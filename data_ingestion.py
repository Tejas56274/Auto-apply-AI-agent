import os
import PyPDF2
import requests

def extract_text_from_resume(pdf_path):
    """Extract raw text content from a local resume PDF file.

    Returns the concatenated text of all pages or ``None`` on failure.
    """
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        print("✅ Resume text successfully extracted!")
        return text
    except Exception as e:
        print(f"❌ Error reading PDF: {e}")
        return None

def fetch_live_jobs(query="Data Scientist in India", num_pages=1):
    """Fetch active job openings from the JSearch V2 API.

    The RapidAPI key is read from the ``JSEARCH_API_KEY`` environment variable.
    If the variable is missing, the function falls back to a static mock list so
    that the demo remains functional without exposing secrets.
    """
    url = "https://jsearch.p.rapidapi.com/search-v2"
    querystring = {
        "query": query,
        "num_pages": str(num_pages),
        "country": "us",
        "date_posted": "all",
    }

    api_key = os.getenv("JSEARCH_API_KEY")
    if not api_key:
        print("⚠️ JSEARCH_API_KEY not set – using mock job data for demo purposes.")
        return _mock_jobs()

    headers = {
        "Content-Type": "application/json",
        "x-rapidapi-host": "jsearch.p.rapidapi.com",
        "x-rapidapi-key": api_key,
    }

    try:
        print(f"🔍 Fetching jobs for query: '{query}'...")
        response = requests.get(url, headers=headers, params=querystring, timeout=10)
        if response.status_code == 200:
            job_data = response.json()
            jobs_list = job_data.get("data", [])
            print(f"✅ Successfully fetched {len(jobs_list)} jobs from Live API!")
            return jobs_list
        else:
            print(f"⚠️ Live API returned status {response.status_code}. Falling back to mock data.")
            return _mock_jobs()
    except Exception as e:
        print(f"❌ Network error while contacting JSearch API: {e}")
        return _mock_jobs()

def _mock_jobs():
    """Return a static list of job dictionaries used when the real API is unavailable.
    The keys match the structure expected by downstream code (title, company, desc, url).
    """
    return [
        {
            "title": "Data Science Intern",
            "company": "Deloitte India",
            "location": "India",
            "desc": "We are seeking a 3rd year engineering student for a Data Science role. Requirements: Hands-on experience building stock prediction systems, Machine Learning modeling, Neural Networks, TensorFlow, and Python scripting. Experience with dashboard tools like Tableau is a huge plus.",
            "url": "#",
        },
        {
            "title": "Junior Data Analyst",
            "company": "TCS Bangalore",
            "location": "India",
            "desc": "Looking for fresh graduates with proficiency in Core Python, SQL databases, and Excel dashboards. Understanding of deep learning or NLP model deployment is good to have but not mandatory.",
            "url": "#",
        },
        {
            "title": "Java Backend Developer",
            "company": "Tech Mahindra",
            "location": "India",
            "desc": "Hiring core software development engineers. Must have excellent command over Core Java, Spring Boot microservices, Hibernate, AWS cloud infrastructure architecture, and system integration patterns.",
            "url": "#",
        },
    ]
