"""
generate_dataset.py
--------------------
Generates a synthetic but realistic email spam/ham dataset for the
Email Spam Classifier project. Combines template phrases + randomization
to produce diverse, non-trivial examples so the classifier has to learn
real patterns rather than memorize a handful of exact messages.

Note: In a production setting you would use a public dataset such as the
UCI SMS Spam Collection or Kaggle's "Spam Mails Dataset". This script
creates an equivalent dataset locally so the project runs end-to-end
without external downloads.
"""

import random
import csv

random.seed(42)

# ---------- SPAM building blocks ----------
spam_openers = [
    "CONGRATULATIONS!", "URGENT NOTICE:", "FINAL REMINDER:", "You have been selected!",
    "ACT NOW", "Limited time offer", "Dear Winner,", "ATTENTION:", "Hello Valued Customer,",
    "Breaking:", "IMPORTANT:", "You've been chosen"
]
spam_bodies = [
    "you have won a ${amt} prize in our lottery draw. Claim your reward now by clicking the link below.",
    "your account will be suspended in 24 hours unless you verify your details immediately.",
    "act now to claim your FREE {item} before this offer expires tonight!",
    "we noticed unusual activity on your account. Confirm your password to avoid permanent lock.",
    "earn ${amt} per week working from home, no experience required, sign up today.",
    "your package could not be delivered. Pay a small fee of ${amt} to reschedule delivery.",
    "get {item} absolutely free, just cover shipping and handling of ${amt}.",
    "click here to claim your inheritance of ${amt} from a distant relative.",
    "this is your final chance to lower your credit card interest rate to 0%.",
    "you are pre-approved for a loan of ${amt}, no credit check needed.",
    "singles in your area want to meet you tonight, click now.",
    "make ${amt} a day trading crypto with our proven secret system.",
    "your subscription payment of ${amt} failed, update your billing info now.",
    "exclusive deal just for you: buy one {item} get one free, limited stock.",
    "verify your bank account now or it will be permanently closed.",
]
spam_closers = [
    "Click here: http://claim-now-reward.win", "Reply YES to confirm.",
    "Visit http://secure-verify-account.info immediately.",
    "Limited slots available, don't miss out!", "This offer expires in 2 hours.",
    "Unsubscribe not available for winners.", "Call now: 1-800-555-0199.",
    "Offer valid for the next 30 minutes only."
]
amounts = ["500", "1,000", "5,000", "10,000", "250", "2,500", "750", "50,000"]
items = ["iPhone", "gift card", "vacation package", "laptop", "smartwatch", "cruise ticket"]

# ---------- HAM (legitimate) building blocks ----------
ham_openers = [
    "Hi team,", "Hey,", "Good morning,", "Hello,", "Dear all,", "Hi John,",
    "Hi Sarah,", "Quick update:", "Hi,", "Hello team,"
]
ham_bodies = [
    "just wanted to confirm our meeting scheduled for {day} at {time}.",
    "attached is the report you asked for, let me know if anything needs changes.",
    "can we push the project deadline by a couple of days? I need more time for testing.",
    "thanks for the quick response yesterday, really appreciate the help.",
    "here are the notes from today's standup, please review before tomorrow.",
    "the invoice for last month has been processed and paid.",
    "reminder that the office will be closed on {day} for the holiday.",
    "I've uploaded the latest code changes to the repository, please review the pull request.",
    "let's catch up over coffee sometime this week to discuss the roadmap.",
    "the client approved the proposal, we can start the next phase.",
    "please find attached the agenda for our {day} sync.",
    "your order has been shipped and should arrive within 3-5 business days.",
    "reminder: your appointment with the dentist is on {day} at {time}.",
    "thanks for submitting the assignment on time, grades will be released next week.",
    "can you review this document and share your feedback by end of day?",
]
ham_closers = [
    "Best regards,", "Thanks,", "Cheers,", "Talk soon,", "Regards,",
    "Let me know if you have questions.", "Have a great day!", "Looking forward to it."
]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
times = ["10:00 AM", "2:30 PM", "9:00 AM", "4:00 PM", "11:15 AM"]
signers = ["Alex", "Priya", "Sam", "Maria", "David", "Team Lead", "HR Dept."]

# A few tricky "borderline" ham messages that use money/urgency words
# (marketing newsletters, real billing reminders) to make the task non-trivial
tricky_ham = [
    "Hi, this is a reminder that your invoice of ${amt} is due on {day}. Thanks, Accounts Team",
    "Hello, our annual sale starts {day} - up to 30% off {item}s for newsletter subscribers. Cheers, Marketing",
    "Hey, don't forget to claim your loyalty points before they expire this {day}. Regards, Support",
    "Hi, your refund of ${amt} has been processed and will reflect in 3-5 business days. Thanks, Billing",
    "Reminder: your subscription renews on {day} for ${amt}, cancel anytime from account settings. Regards, Team",
    "Hello, congratulations on completing the course! Your certificate is attached. Regards, Training Team",
    "Hi, your order confirmation: {item} will be delivered by {day}. Thanks for shopping with us.",
    "Dear customer, click here to update your delivery address for your upcoming order. Thanks, Logistics",
]

# Spam that mimics a calmer, professional tone (harder to separate)
tricky_spam = [
    "Hello, this is a courtesy notice that your account requires verification, please update your details at your earliest convenience.",
    "Dear customer, we are pleased to inform you of a special reward of ${amt} pending on your account, please confirm to proceed.",
    "Hi, our records show a pending refund of ${amt} for you, kindly verify your bank details to receive it.",
    "Good day, you have been shortlisted for a free {item} as part of our loyalty program, please confirm your address.",
    "Hello, please review and confirm your payment information to continue enjoying uninterrupted service.",
]

# Typo/noise injector to make the text messier and more realistic
def add_noise(text, p=0.15):
    words = text.split()
    for i in range(len(words)):
        if random.random() < p and len(words[i]) > 3:
            w = list(words[i])
            j = random.randrange(len(w))
            w[j] = random.choice("abcdefghijklmnopqrstuvwxyz")
            words[i] = "".join(w)
    if random.random() < 0.3:
        words.append(random.choice(["thanks", "plz", "asap", "fyi", ""]))
    return " ".join(words).strip()

def make_spam():
    if random.random() < 0.30:
        msg = random.choice(tricky_spam).format(amt=random.choice(amounts), item=random.choice(items))
        return add_noise(msg, p=0.12)
    opener = random.choice(spam_openers)
    body = random.choice(spam_bodies).format(amt=random.choice(amounts), item=random.choice(items))
    closer = random.choice(spam_closers)
    msg = f"{opener} {body} {closer}"
    return add_noise(msg, p=0.12)

def make_ham():
    if random.random() < 0.30:
        msg = random.choice(tricky_ham).format(
            amt=random.choice(amounts), item=random.choice(items),
            day=random.choice(days)
        )
        return add_noise(msg, p=0.12)
    opener = random.choice(ham_openers)
    body = random.choice(ham_bodies).format(day=random.choice(days), time=random.choice(times))
    closer = random.choice(ham_closers)
    signer = random.choice(signers)
    msg = f"{opener} {body} {closer} {signer}"
    return add_noise(msg, p=0.12)

N_SPAM = 350
N_HAM = 350

rows = []
seen = set()
attempts = 0
while len(rows) < N_SPAM and attempts < N_SPAM * 20:
    msg = make_spam()
    attempts += 1
    if msg not in seen:
        seen.add(msg)
        rows.append((msg, "spam"))
attempts = 0
while len(rows) < N_SPAM + N_HAM and attempts < N_HAM * 20:
    msg = make_ham()
    attempts += 1
    if msg not in seen:
        seen.add(msg)
        rows.append((msg, "ham"))

random.shuffle(rows)

with open("/home/claude/EmailSpamClassifier/data/emails.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "label"])
    writer.writerows(rows)

print(f"Generated {len(rows)} rows -> data/emails.csv")
print(f"Spam: {sum(1 for r in rows if r[1]=='spam')}, Ham: {sum(1 for r in rows if r[1]=='ham')}")
