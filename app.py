"""
app.py
------
Flask backend for the Phishing Email Detection dashboard.

Endpoints:
  GET  /                 -> serves the dashboard (templates/index.html)
  POST /api/analyze      -> accepts an uploaded .eml file, parses it,
                             runs the trained scikit-learn model, and
                             returns a full JSON report used to render
                             the dashboard table.

Run:
    python app.py
Then open:
    http://127.0.0.1:5000
"""

import os
import re
import json
import joblib
import email
from email import policy
from email.parser import BytesParser
from flask import Flask, request, jsonify, render_template
from scipy.sparse import hstack, csr_matrix

from feature_extraction import (
    extract_urls, analyze_urls, build_feature_row, FEATURE_COLUMNS,
    parse_auth_results, extract_sender_domain, extract_display_name,
    extract_first_hop_ip, extract_mentioned_username, URGENCY_WORDS,
    _count_occurrences,
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# ---------------------------------------------------------------------
# Load trained model artifacts once at startup
# ---------------------------------------------------------------------
_model = None
_vectorizer = None
_scaler = None
_metrics = {}


def load_artifacts():
    global _model, _vectorizer, _scaler, _metrics
    try:
        _model = joblib.load(os.path.join(MODEL_DIR, "phishing_model.pkl"))
        _vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
        _scaler = joblib.load(os.path.join(MODEL_DIR, "numeric_scaler.pkl"))
        with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
            _metrics = json.load(f)
    except FileNotFoundError:
        print("!! Model artifacts not found. Run: python model/train_model.py first.")


load_artifacts()


def get_body_text(msg):
    """Extract the best-effort plain text body from an email.message.Message."""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                try:
                    return part.get_content()
                except Exception:
                    return part.get_payload(decode=True).decode(errors="ignore")
        # fall back to text/html stripped of tags
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                try:
                    html = part.get_content()
                except Exception:
                    html = part.get_payload(decode=True).decode(errors="ignore")
                return re.sub("<[^<]+?>", " ", html)
        return ""
    else:
        try:
            return msg.get_content()
        except Exception:
            return msg.get_payload(decode=True).decode(errors="ignore") if msg.get_payload() else ""


def check_domain_authorized(sender_domain, auth):
    """
    A simple, explainable 'is this domain authorized to send this mail'
    check: authorized only if SPF AND DKIM AND DMARC all explicitly pass.
    Anything else (missing header, fail, softfail, none) is flagged.
    """
    if not sender_domain:
        return False
    return auth["spf"] == "pass" and auth["dkim"] == "pass" and auth["dmarc"] == "pass"


def has_attachments(msg):
    if not msg.is_multipart():
        return False
    for part in msg.walk():
        disp = str(part.get("Content-Disposition") or "")
        if "attachment" in disp:
            return True
    return False


@app.route("/")
def index():
    return render_template("index.html", metrics=_metrics)


@app.route("/api/metrics")
def api_metrics():
    return jsonify(_metrics)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if _model is None:
        return jsonify({"error": "Model not trained yet. Run `python model/train_model.py` on the server first."}), 500

    if "emlfile" not in request.files:
        return jsonify({"error": "No file uploaded. Please attach a .eml file."}), 400

    file = request.files["emlfile"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        msg = BytesParser(policy=policy.default).parse(file.stream)
    except Exception as e:
        return jsonify({"error": f"Could not parse .eml file: {e}"}), 400

    # ---- Header extraction -------------------------------------------------
    subject = msg.get("Subject", "") or ""
    from_header = msg.get("From", "") or ""
    to_header = msg.get("To", "") or ""
    date_header = msg.get("Date", "") or ""
    auth_header = msg.get("Authentication-Results")
    received_headers = msg.get_all("Received", []) or []

    sender_domain = extract_sender_domain(from_header)
    sender_display_name = extract_display_name(from_header)
    auth = parse_auth_results(auth_header)
    source_ip = extract_first_hop_ip(received_headers)
    domain_authorized = check_domain_authorized(sender_domain, auth)

    # ---- Body + URL extraction ---------------------------------------------
    body = get_body_text(msg) or ""
    urls = extract_urls(body)
    url_details = analyze_urls(urls)
    mentioned_username = extract_mentioned_username(body)
    attachments_present = has_attachments(msg)

    full_text_lower = f"{subject}\n{body}".lower()
    urgency_hits = [w for w in URGENCY_WORDS if w in full_text_lower]
    has_urgency = len(urgency_hits) > 0

    # ---- ML prediction -------------------------------------------------------
    feats = build_feature_row(subject, body, from_header, auth_header, url_details)
    numeric_vector = [[feats[c] for c in FEATURE_COLUMNS]]
    text_vec = _vectorizer.transform([f"{subject}\n{body}"])
    numeric_scaled = _scaler.transform(numeric_vector)
    X = hstack([text_vec, csr_matrix(numeric_scaled)])

    pred = int(_model.predict(X)[0])
    proba = _model.predict_proba(X)[0]
    phishing_probability = float(proba[1])
    verdict = "phishing" if pred == 1 else "safe"

    # Feature importance-driven "reasons" for transparency on the dashboard
    reasons = []
    if feats["spf_fail_or_none"] or feats["dkim_fail_or_none"] or feats["dmarc_fail_or_none"]:
        reasons.append("SPF/DKIM/DMARC authentication is missing or failing")
    if feats["has_ip_url"]:
        reasons.append("A URL uses a raw IP address instead of a domain name")
    if feats["has_shortener"]:
        reasons.append("A URL shortener is used, hiding the real destination")
    if feats["has_at_symbol_trick"]:
        reasons.append("A URL contains an '@' trick to disguise the real domain")
    if feats["num_http_urls"] > 0:
        reasons.append("One or more links use insecure HTTP instead of HTTPS")
    if has_urgency:
        reasons.append("Subject/body uses urgency or threat language")
    if feats["generic_greeting"]:
        reasons.append("Generic greeting used instead of your actual name")
    if feats["credential_word_count"] > 0:
        reasons.append("Email asks for credentials, passwords, or payment details")
    if not reasons and verdict == "safe":
        reasons.append("No major red flags detected: authentication passes and no suspicious URLs found")

    report = {
        "verdict": verdict,  # "phishing" or "safe"
        "phishing_probability": round(phishing_probability * 100, 1),
        "reasons": reasons,
        "email": {
            "sender_display_name": sender_display_name,
            "sender_address": re.search(r'@([\w.-]+)', from_header) and from_header,
            "from_header_raw": from_header,
            "sender_domain": sender_domain,
            "to": to_header,
            "date": date_header,
            "subject": subject,
            "mentioned_username": mentioned_username,
            "attachments_present": attachments_present,
        },
        "authentication": {
            "spf": auth["spf"],
            "dkim": auth["dkim"],
            "dmarc": auth["dmarc"],
            "domain_authorized": domain_authorized,
        },
        "network": {
            "source_ip": source_ip or "Not found in headers",
            "virustotal_check_url": f"https://www.virustotal.com/gui/ip-address/{source_ip}" if source_ip else "https://www.virustotal.com/gui/home/search",
        },
        "urgency": {
            "detected": has_urgency,
            "matched_phrases": urgency_hits[:5],
        },
        "urls": url_details,
        "body_preview": body.strip()[:600],
    }
    return jsonify(report)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
