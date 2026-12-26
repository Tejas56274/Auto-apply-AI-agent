import requests
from datetime import datetime

# Google Apps Script Webhook URL for logging job applications.
# Replace the placeholder with your actual deployed script URL.
WEBHOOK_URL = "https://script.google.com/macros/s/AKfycbz8FJBKLMDJ_F6NrPzA4bcW5JDMHYgpDVj-2x73QtAfRfj9eNMGFb5ybz7e2y0cLPlOKg/exec"
# Placeholder URL used during development; kept for validation.
PLACEHOLDER_URL = "https://script.google.com/macros/s/AKfycbzUpSZRD1pq4-3fVqW8Q5xg2GtEzrFN042RREOeLSBF/dev"


def log_to_google_sheet(job_title, company, ats_score, status="Applied"):
    """Send a job application record to a Google Sheet via Apps Script webhook.

    Args:
        job_title (str): Title of the job.
        company (str): Company offering the job.
        ats_score (float): Matching score (0.0‑1.0).
        status (str, optional): Application status. Defaults to "Applied".

    Returns:
        bool: ``True`` if the request succeeded (HTTP 200), ``False`` otherwise.
    """
    # Verify that a real webhook URL has been provided.
    if WEBHOOK_URL == PLACEHOLDER_URL:
        print("❌ Error: Missing Google Apps Script Web App URL in sheets_logger.py.")
        return False

    current_date = datetime.now().strftime("%d/%m/%Y")

    payload = {
        "task_name": f"{job_title} at {company}",
        "task_type": "Automated Apply",
        "assigned_to": "Tejas AI Agent",
        "planned_date": current_date,
        "actual_date": current_date,
        "status": status,
        "score": f"{ats_score * 100:.2f}%"
    }

    try:
        print("📤 Sending tracking data to Google Sheet ledger via Webhook...")
        response = requests.post(WEBHOOK_URL, json=payload)
        if response.status_code == 200:
            print(f"📊 Cloud Sync Success! Logged entry for {job_title} into Google Sheets.")
            return True
        else:
            print(f"❌ Cloud Sheet Synchronization Failed. HTTP Status Code: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error connecting to Google Sheets Endpoint: {e}")
        return False
    