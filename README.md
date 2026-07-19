# Phishing Email Detection Model — Project 3

A working scikit-learn phishing classifier with a Flask backend and a clean
HTML/CSS/JS dashboard. Upload a real `.eml` file → click **Analyze** → get a
full report: sender, domain, SPF/DKIM/DMARC, source IP, domain authorization,
URL risk analysis, urgency detection, and a red/green ML verdict.

Live Link of my Project: https://phishing-email-detector-mt3uqur8f-sanjaykumar-ps-projects.vercel.app/

## Why this isn't literally "all one HTML file"

You asked for scikit-learn to be *genuinely integrated*, not faked. scikit-learn
is a Python library — it cannot run inside a browser. So the real, honest
architecture is:

- **Python (scikit-learn)** trains and runs the actual ML model
- **Flask** is the thin bridge: it loads the trained model and exposes one
  API endpoint (`/api/analyze`)
- **One HTML file** (`templates/index.html`) is the entire frontend —
  HTML + CSS + JS all in a single file, exactly as you asked for the UI layer

This is the standard, correct way to ship an ML web app. A version that fakes
the model in JavaScript would look identical but wouldn't be real.

## Project structure

```
phishing_detector/
├── app.py                     # Flask backend + /api/analyze endpoint
├── feature_extraction.py      # Shared feature engineering (train + inference)
├── requirements.txt
├── data/
│   └── generate_dataset.py    # Generates a labeled training dataset
├── model/
│   ├── train_model.py         # Trains the model, prints accuracy + confusion matrix
│   ├── phishing_model.pkl     # (generated) trained RandomForest
│   ├── tfidf_vectorizer.pkl   # (generated)
│   ├── numeric_scaler.pkl     # (generated)
│   ├── metrics.json           # (generated) accuracy/AUC/confusion matrix
│   └── confusion_matrix.png   # (generated) plotted confusion matrix
└── templates/
    └── index.html             # The entire dashboard: HTML + CSS + JS
```

## How to run it

```bash
cd phishing_detector
pip install -r requirements.txt

# 1. Generate the training dataset
python data/generate_dataset.py

# 2. Train the model (prints accuracy + confusion matrix)
python model/train_model.py

# 3. Start the dashboard
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, upload a `.eml` file,
and click **Analyze Email**.

### How to get a `.eml` file to test with
- **Gmail**: open the email → ⋮ menu → "Show original" → "Download original"
- **Outlook**: drag the email from your inbox onto your desktop
- **Apple Mail**: File → Save As → format "Raw Message Source"

## What the ML model actually does

Two feature sources are combined for every email:

1. **TF-IDF text features** — word/bigram patterns across the subject + body
   (captures general phishing language patterns)
2. **17 engineered numeric features** — things a human analyst would check:
   urgency-word count, credential-request keywords, number of HTTP vs HTTPS
   links, whether a URL uses a raw IP address, URL shorteners, the classic
   `http://real-site.com@evil.com` trick, SPF/DKIM/DMARC pass/fail, generic
   greetings, sender's mail provider, subject/body length

These are concatenated and fed into a `RandomForestClassifier`
(`class_weight="balanced"`, 300 trees). `train_model.py` prints and saves:
- **Accuracy**
- **ROC AUC**
- **Confusion matrix** (printed to console AND saved as `confusion_matrix.png`)
- Full precision/recall/F1 classification report

**Important honesty note**: the training data (`data/generate_dataset.py`)
is *synthetic* — templated example phishing/legitimate emails — because this
environment has no general internet access to download a real corpus. It
gets ~100% accuracy on its own test set, which is expected and not
meaningful on its own: templated data is too easy to separate. The pipeline
(feature extraction → TF-IDF → RandomForest → evaluation) is fully real and
will behave identically on real data.

**To push this to genuinely realistic accuracy for your report**, replace
`data/emails.csv` with a real-world dataset, keeping the same columns
(`subject, body, from_header, auth_header, label`):
- Kaggle: search "Phishing Email Detection Dataset" (several public options)
- Nazario Phishing Corpus (well-known phishing sample set)
- Enron Email Dataset (a common legitimate-email baseline)

Re-run `python model/train_model.py` afterward — no other code changes needed.

## How the dashboard checks each thing you asked for

| Requirement | Where it's implemented |
|---|---|
| Sender + domain | Parsed from the `From:` header |
| Arrival date/time | Parsed from the `Date:` header |
| Subject | Parsed from the `Subject:` header |
| SPF / DKIM / DMARC | Parsed from the `Authentication-Results` header |
| Source IP | Extracted from `Received:` header chain (first public IP) |
| Domain authorized? | True only if SPF **and** DKIM **and** DMARC all explicitly pass |
| URL analysis | Every URL in the body is checked for: HTTP vs HTTPS, raw-IP host, shortener, `@` trick, excess subdomains |
| Phishing / Safe verdict | RandomForest prediction, shown in red (phishing) or green (safe) |
| Urgency detection | Keyword match against a list of urgency/threat phrases |
| Username mentioned | Lightweight regex looking for a name after "Dear/Hello/Hi" |
| Message content | Body preview shown in the report table |
| HTTP vs HTTPS check | Flagged per-URL in the URL Analysis section |

## Checking a sender IP on VirusTotal (also in the dashboard's Section 4)

1. Copy the **Network Origin IP** shown in the report after analyzing an email.
2. Go to https://www.virustotal.com/gui/home/search and paste it in.
3. Open the **Detection** tab — shows how many security vendors flag it as malicious.
4. Open the **Relations** tab — shows other domains hosted on/linked to that IP.
5. Any meaningful detection count is a strong signal to treat the email as phishing.

## What is phishing? (for your project writeup)

Phishing is a social-engineering attack where an attacker impersonates a
trusted sender to trick the recipient into clicking a malicious link,
downloading malware, or revealing credentials, OTPs, or payment details. Key
recognizable patterns: manufactured urgency, mismatched/lookalike domains,
generic greetings, requests for credentials, and failing email
authentication (SPF/DKIM/DMARC).
