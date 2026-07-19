"""
generate_dataset.py
--------------------
Generates a labeled dataset of phishing vs. legitimate emails for training.

NOTE FOR SANJAY:
This uses templated synthetic emails (randomized combinations of
realistic phishing/legit patterns) because the sandbox this was built
in has no general internet access to download a real corpus. The
pipeline (feature extraction -> TF-IDF -> model) is fully real and
will work identically on a real dataset.

For your project writeup / to push accuracy further on real-world
data, swap this file's output for a public dataset such as:
  - Kaggle: "Phishing Email Detection" datasets
  - Nazario Phishing Corpus (phishing samples)
  - Enron Email Dataset (legitimate samples)
Just make sure the final CSV has columns: subject, body, from_header,
auth_header, label   (label = 1 for phishing, 0 for legitimate)
"""

import random
import csv
import os

random.seed(42)

LEGIT_SENDERS = [
    ("LinkedIn", "notifications@linkedin.com"),
    ("GitHub", "noreply@github.com"),
    ("Amazon", "auto-confirm@amazon.com"),
    ("Netflix", "info@netflix.com"),
    ("Your Bank", "alerts@icicibank.com"),
    ("HR Team", "hr@yourcompany.com"),
    ("Google", "no-reply@accounts.google.com"),
    ("Zoom", "no-reply@zoom.us"),
    ("Coursera", "no-reply@coursera.org"),
    ("Flipkart", "noreply@flipkart.com"),
]

PHISH_SENDERS = [
    ("Account Security", "security@paypa1-verify.com"),
    ("IT Support", "admin@company-portal-secure.net"),
    ("Bank Alert", "support@icici-bank-verify.com"),
    ("Amazon Support", "update@amaz0n-billing.com"),
    ("Microsoft Team", "alert@microsoft-office365-verify.com"),
    ("Netflix Billing", "billing@netflix-account-update.com"),
    ("HR Department", "hr@company-update-portal.com"),
    ("Delivery Notice", "tracking@dhl-parcel-delivery.net"),
    ("Tax Refund", "refund@irs-govrefund.com"),
    ("Your Bank", "noreply@secure-login-bankverify.com"),
]

LEGIT_SUBJECTS = [
    "Your monthly statement is ready",
    "New comment on your pull request",
    "Your order has shipped",
    "Meeting reminder: Team sync tomorrow",
    "Your subscription receipt",
    "New sign-in to your Google Account from Chrome",
    "Welcome to the course - here's how to get started",
    "Your weekly summary",
    "Reminder: complete your timesheet",
    "Invoice for your recent purchase",
]

PHISH_SUBJECTS = [
    "Urgent: Your account will be suspended in 24 hours",
    "Security Alert: Unusual activity detected - verify now",
    "Action Required: Confirm your billing information immediately",
    "Your package could not be delivered - click to reschedule",
    "Final Notice: Your password expires today",
    "You have a pending refund - claim it now",
    "Immediate action required: unauthorized login attempt",
    "Your account has been locked, verify your identity",
    "Congratulations! You've won a gift card, claim now",
    "IT Notice: Your mailbox will be deleted, verify now",
]

LEGIT_BODIES = [
    "Hi {name},\n\nJust a quick note to let you know your recent order (#{oid}) has "
    "shipped and should arrive within 3-5 business days. You can track it from your "
    "account dashboard.\n\nThanks,\nThe Team",

    "Hello {name},\n\nYour statement for this month is now available. Log in to your "
    "account through the usual app or website to review the details at your convenience.\n\n"
    "Regards,\nAccounts Team",

    "Hi {name},\n\nThis is a reminder about tomorrow's 10am team sync. Agenda attached. "
    "Let me know if the time no longer works for you.\n\nBest,\nProject Lead",

    "Hello {name},\n\nWe noticed a new sign-in to your account from a Chrome browser on "
    "Windows. If this was you, no action is needed. If not, please review your account "
    "security settings from within the app.\n\nThanks,\nSecurity Team",

    "Hi {name},\n\nThanks for enrolling! Here is a short guide to help you get started "
    "with the course, including the syllabus and the first assignment deadline.\n\n"
    "Good luck,\nCourse Team",
]

PHISH_BODIES = [
    "Dear {name},\n\nWe detected unusual activity on your account. Your account will be "
    "suspended in 24 hours unless you verify your identity immediately. Click here to "
    "confirm your details: {url}\n\nFailure to act immediately will result in permanent "
    "suspension.\n\nSecurity Team",

    "Dear Customer,\n\nYour payment method could not be verified. Please update your "
    "billing information and password immediately to avoid service interruption: {url}\n\n"
    "This is urgent, act now.\n\nBilling Department",

    "Dear {name},\n\nCongratulations! You have won a $500 gift card. Claim your reward "
    "now before it expires in 24 hours: {url} Enter your login credentials to verify "
    "eligibility.\n\nRewards Team",

    "Dear Valued Customer,\n\nOur system detected an unauthorized login attempt from an "
    "unrecognized device. For your security, your account has been temporarily locked. "
    "Verify your account immediately here: {url}\n\nWarning: failure to verify within 24 "
    "hours will result in permanent account closure.\n\nAccount Security",

    "Dear {name},\n\nYour mailbox has exceeded its storage limit and will be deleted "
    "within 24 hours. Click here immediately to verify your credentials and prevent data "
    "loss: {url}\n\nIT Support Team",
]

NAMES = ["Sanjay", "Rahul", "Priya", "Anita", "Vikram", "Divya", "Arjun", "Sneha", "Kiran", "Meera"]

LEGIT_URLS = [
    "https://www.linkedin.com/notifications",
    "https://github.com/notifications",
    "https://www.amazon.in/orders",
    "https://www.netflix.com/account",
    "https://accounts.google.com/security",
    "https://www.coursera.org/learn/dashboard",
]

PHISH_URLS = [
    "http://paypa1-verify.com/login?id=8213",
    "http://192.168.55.10/secure/login.php",
    "http://bit.ly/3xVerifyNow",
    "http://amaz0n-billing.com@evil-server.ru/verify",
    "http://microsoft-office365-verify.com/reset",
    "http://secure-login-bankverify.com/auth?token=xx",
]


def build_auth_header(passing):
    if passing:
        return "mx.google.com; spf=pass smtp.mailfrom=example.com; dkim=pass header.i=@example.com; dmarc=pass header.from=example.com"
    return None  # missing header -> treated as risk signal


def make_legit_row():
    name = random.choice(NAMES)
    display, addr = random.choice(LEGIT_SENDERS)
    subject = random.choice(LEGIT_SUBJECTS)
    body = random.choice(LEGIT_BODIES).format(name=name, oid=random.randint(10000, 99999))
    from_header = f"{display} <{addr}>"
    auth_header = build_auth_header(passing=True)
    return subject, body, from_header, auth_header, 0


def make_phish_row():
    name = random.choice(NAMES)
    display, addr = random.choice(PHISH_SENDERS)
    subject = random.choice(PHISH_SUBJECTS)
    url = random.choice(PHISH_URLS)
    body = random.choice(PHISH_BODIES).format(name=name, url=url)
    from_header = f"{display} <{addr}>"
    auth_header = build_auth_header(passing=False) if random.random() > 0.15 else build_auth_header(passing=True)
    return subject, body, from_header, auth_header, 1


def generate(n_per_class=400):
    rows = []
    for _ in range(n_per_class):
        rows.append(make_legit_row())
        rows.append(make_phish_row())
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = generate(n_per_class=400)
    out_path = os.path.join(os.path.dirname(__file__), "emails.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "body", "from_header", "auth_header", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
