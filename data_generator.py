"""
Synthetic Data Generator for the AI Complaint Registration System.
Generates realistic sample complaints across multiple categories and priorities
so the app and ML classifier work immediately out of the box.
"""

import csv
import os
import random
from datetime import datetime, timedelta

SEED = 42
random.seed(SEED)

SAMPLE_TEMPLATES = [
    ("Billing", "High", [
        "Double charged on my last monthly invoice of Rs. {amt}. Please refund urgently.",
        "Payment deducted via UPI but order status still shows pending for Rs. {amt}.",
        "Incorrect GST amount applied on bill number INV-{num}. Need revised invoice.",
        "Unauthorized late fee added to my account even though I paid before the due date.",
        "Refund for cancelled order ORD-{num} has not been credited after 10 working days."
    ]),
    ("Billing", "Medium", [
        "Unable to download PDF receipt for transaction TXN-{num}.",
        "Promo code discount of Rs. 200 was not applied during checkout.",
        "Requesting breakup of charges for my subscription renewal."
    ]),
    ("Technical", "Urgent", [
        "Application crashes immediately on login after the latest update.",
        "Payment gateway throws 500 Internal Server Error for all users.",
        "Account locked out unexpectedly and password reset OTP is not arriving."
    ]),
    ("Technical", "High", [
        "Dashboard charts fail to load on Chrome and Edge browsers.",
        "Mobile app freezes whenever I try to upload a PDF attachment.",
        "API webhook integration stopped sending notifications since yesterday."
    ]),
    ("Technical", "Medium", [
        "Email notifications are going to spam or delayed by several hours.",
        "Search filter returns irrelevant results when sorting by date.",
        "Dark mode toggle does not save my preference after page refresh."
    ]),
    ("Delivery/Logistics", "High", [
        "Package marked as delivered in {city} but I never received anything.",
        "Order ORD-{num} is delayed by 5 days with no tracking updates.",
        "Received a completely damaged box with broken items inside."
    ]),
    ("Delivery/Logistics", "Medium", [
        "Wrong item colour delivered instead of what I ordered.",
        "Delivery executive did not call before leaving the parcel at the gate.",
        "Need to reschedule delivery slot for order ORD-{num}."
    ]),
    ("Service Quality", "High", [
        "Customer support executive disconnected the call rudely without resolving my issue.",
        "No response on support ticket TKT-{num} for over 72 hours.",
        "Repeatedly transferred between departments with zero resolution."
    ]),
    ("Service Quality", "Low", [
        "Suggestion to add live chat support in regional languages.",
        "Store staff in {city} took a long time to process a simple return.",
        "Packaging quality could be improved for fragile products."
    ]),
    ("Safety/Compliance", "Urgent", [
        "Received an expired product which poses a serious health risk.",
        "Suspicious phishing SMS claiming to be from your support team asking for OTP.",
        "Personal phone number and email seem to be exposed in a public invoice link."
    ]),
    ("Safety/Compliance", "High", [
        "Data deletion request under privacy policy has not been processed.",
        "Defective charger sparked when plugged in; potential electrical hazard."
    ])
]

NAMES = [
    "Aarav Sharma", "Priya Nair", "Rohan Verma", "Ananya Iyer", "Vikram Reddy",
    "Sneha Kulkarni", "Karthik Menon", "Meera Patel", "Siddharth Joshi", "Divya Rao",
    "Arjun Malhotra", "Neha Gupta", "Pranav Deshmukh", "Kavya Subramanian", "Rahul Bhatia"
]

CITIES = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi", "Kolkata", "Kochi"]
STATUSES = ["Open", "In Progress", "Resolved", "Closed"]
DEPTS = {
    "Billing": "Finance & Billing",
    "Technical": "IT & Engineering",
    "Delivery/Logistics": "Logistics & Dispatch",
    "Service Quality": "Customer Experience",
    "Safety/Compliance": "Trust, Safety & Legal"
}


def generate_sample_data(output_path="data/complaints_sample.csv", num_records=120):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    now = datetime.now()
    rows = []

    for i in range(1, num_records + 1):
        category, priority, templates = random.choice(SAMPLE_TEMPLATES)
        template = random.choice(templates)
        desc = template.format(
            amt=random.choice([499, 1250, 2499, 3800, 750]),
            num=random.randint(1000, 9999),
            city=random.choice(CITIES)
        )
        name = random.choice(NAMES)
        email = f"{name.lower().replace(' ', '.')}{random.randint(10,99)}@example.com"
        phone = f"+91-{random.randint(70000, 99999)}{random.randint(10000, 99999)}"
        created_at = (now - timedelta(days=random.randint(0, 30), hours=random.randint(0, 23))).strftime("%Y-%m-%d %H:%M")
        status = random.choices(STATUSES, weights=[35, 30, 25, 10])[0]

        rows.append({
            "ticket_id": f"CMP-{1000 + i}",
            "created_at": created_at,
            "name": name,
            "email": email,
            "phone": phone,
            "city": random.choice(CITIES),
            "category": category,
            "priority": priority,
            "department": DEPTS[category],
            "status": status,
            "description": desc,
            "remarks": "Auto-triaged by AI classifier." if status == "Open" else f"Assigned to {DEPTS[category]} team."
        })

    fieldnames = [
        "ticket_id", "created_at", "name", "email", "phone", "city",
        "category", "priority", "department", "status", "description", "remarks"
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} sample complaints at {output_path}")


if __name__ == "__main__":
    generate_sample_data()
