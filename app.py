"""
Smart Complaint Registration & Triage System (Streamlit App)
------------------------------------------------------------
Summary:
An interactive, end-to-end complaint registration and management application
powered by Python, Streamlit, pandas, and scikit-learn. Users can register
complaints with real-time AI/ML auto-categorization and priority prediction,
track ticket status by ID, and manage/analyze complaints in the Admin Dashboard.
"""

import os
from datetime import datetime
import pandas as pd
import streamlit as st

from data_generator import generate_sample_data
from ml_model import ComplaintClassifier, DEPT_MAP

# Page configuration
st.set_page_config(
    page_title="Smart Complaint Registration System",
    page_icon="📝",
    layout="wide"
)

DATA_PATH = os.path.join("data", "complaints_sample.csv")
STATUS_OPTIONS = ["Open", "In Progress", "Resolved", "Closed"]
PRIORITY_OPTIONS = ["Low", "Medium", "High", "Urgent"]
CATEGORY_OPTIONS = list(DEPT_MAP.keys())


def load_data() -> pd.DataFrame:
    """Load complaints CSV; generate sample data if file does not exist."""
    if not os.path.exists(DATA_PATH):
        generate_sample_data(DATA_PATH, num_records=120)
    return pd.read_csv(DATA_PATH)


def save_data(df: pd.DataFrame):
    """Persist updated complaints DataFrame back to CSV."""
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)


def get_next_ticket_id(df: pd.DataFrame) -> str:
    """Generate the next sequential ticket ID (e.g., CMP-1121)."""
    if df.empty or "ticket_id" not in df.columns:
        return "CMP-1001"
    nums = (
        df["ticket_id"]
        .astype(str)
        .str.extract(r"(\d+)")[0]
        .dropna()
        .astype(int)
    )
    next_num = int(nums.max()) + 1 if not nums.empty else 1001
    return f"CMP-{next_num}"


@st.cache_resource
def train_classifier(_df: pd.DataFrame) -> ComplaintClassifier:
    """Train and cache the TF-IDF + Logistic Regression classifier."""
    clf = ComplaintClassifier()
    clf.train(_df)
    return clf


def main():
    st.title("Smart Complaint Registration & Triage System")
    st.caption("AI-assisted complaint intake, automated categorization, ticket tracking, and analytics.")

    df = load_data()
    classifier = train_classifier(df)

    # Sidebar navigation
    page = st.sidebar.radio(
        "Navigation",
        ["Register Complaint", "Track Ticket", "Admin Dashboard & Analytics"]
    )
    st.sidebar.markdown("---")
    st.sidebar.metric("Total Tickets", len(df))
    st.sidebar.metric("Open Tickets", int((df["status"] == "Open").sum()))

    # ------------------------------------------------------------------
    # PAGE 1: REGISTER COMPLAINT
    # ------------------------------------------------------------------
    if page == "Register Complaint":
        st.header("Register a New Complaint")
        st.write("Describe your issue below. Our ML model will automatically suggest a category, priority, and responsible department.")

        col_left, col_right = st.columns([2, 1])

        with col_left:
            with st.form("complaint_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                name = c1.text_input("Full Name *", placeholder="e.g., Aarav Sharma")
                email = c2.text_input("Email Address *", placeholder="e.g., aarav@example.com")

                c3, c4 = st.columns(2)
                phone = c3.text_input("Phone Number", placeholder="e.g., +91-9876543210")
                city = c4.text_input("City / Location", placeholder="e.g., Chennai")

                description = st.text_area(
                    "Complaint Description *",
                    height=140,
                    placeholder="Provide clear details about the issue (e.g., order ID, billing amount, error message)..."
                )

                submitted = st.form_submit_button("Submit Complaint", type="primary")

                if submitted:
                    if not name.strip() or not email.strip() or not description.strip():
                        st.error("Please fill in all required fields marked with *.")
                    else:
                        prediction = classifier.predict(description)
                        ticket_id = get_next_ticket_id(df)
                        new_row = {
                            "ticket_id": ticket_id,
                            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "name": name.strip(),
                            "email": email.strip(),
                            "phone": phone.strip() or "Not Provided",
                            "city": city.strip() or "Not Provided",
                            "category": prediction["category"],
                            "priority": prediction["priority"],
                            "department": prediction["department"],
                            "status": "Open",
                            "description": description.strip(),
                            "remarks": f"Auto-triaged ({prediction['category_confidence']}% conf.)"
                        }
                        df = pd.concat([pd.DataFrame([new_row]), df], ignore_index=True)
                        save_data(df)
                        st.cache_resource.clear()

                        st.success(f"Complaint registered successfully! Your Ticket ID is **{ticket_id}**.")
                        st.info(
                            f"**AI Triage Result** — Category: **{prediction['category']}** "
                            f"({prediction['category_confidence']}%) | "
                            f"Priority: **{prediction['priority']}** "
                            f"({prediction['priority_confidence']}%) | "
                            f"Assigned to: **{prediction['department']}**"
                        )

        with col_right:
            st.subheader("Live AI Triage Preview")
            preview_text = st.text_area(
                "Test how the AI classifies text:",
                height=110,
                placeholder="Type a sample issue like 'Double charged on my UPI payment'..."
            )
            if preview_text.strip():
                pred = classifier.predict(preview_text)
                st.metric("Predicted Category", f"{pred['category']}", f"{pred['category_confidence']}% confidence")
                st.metric("Predicted Priority", f"{pred['priority']}", f"{pred['priority_confidence']}% confidence")
                st.write(f"**Department:** {pred['department']}")

    # ------------------------------------------------------------------
    # PAGE 2: TRACK TICKET
    # ------------------------------------------------------------------
    elif page == "Track Ticket":
        st.header("Track Your Complaint")
        ticket_query = st.text_input("Enter Ticket ID", placeholder="e.g., CMP-1001").strip().upper()

        if ticket_query:
            match = df[df["ticket_id"].astype(str).str.upper() == ticket_query]
            if match.empty:
                st.warning(f"No complaint found with Ticket ID `{ticket_query}`.")
            else:
                row = match.iloc[0]
                st.subheader(f"Ticket: {row['ticket_id']}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Status", row["status"])
                m2.metric("Priority", row["priority"])
                m3.metric("Category", row["category"])
                m4.metric("Department", row["department"])

                st.markdown("**Complaint Details**")
                st.write(row["description"])
                st.markdown(f"**Submitted By:** {row['name']} ({row['email']}) | **City:** {row['city']}")
                st.markdown(f"**Created At:** {row['created_at']}")
                st.markdown(f"**Latest Remarks:** {row['remarks']}")
        else:
            st.info("Tip: Try searching for `CMP-1001` or any newly submitted ticket ID.")

    # ------------------------------------------------------------------
    # PAGE 3: ADMIN DASHBOARD & ANALYTICS
    # ------------------------------------------------------------------
    else:
        st.header("Admin Dashboard & Analytics")

        # KPI Row
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Complaints", len(df))
        k2.metric("Open", int((df["status"] == "Open").sum()))
        k3.metric("In Progress", int((df["status"] == "In Progress").sum()))
        k4.metric("Resolved / Closed", int(df["status"].isin(["Resolved", "Closed"]).sum()))

        # Charts
        ch1, ch2 = st.columns(2)
        with ch1:
            st.subheader("Complaints by Category")
            st.bar_chart(df["category"].value_counts())
        with ch2:
            st.subheader("Complaints by Priority")
            st.bar_chart(df["priority"].value_counts())

        st.markdown("---")
        st.subheader("Filter & Manage Tickets")

        f1, f2, f3 = st.columns(3)
        sel_status = f1.multiselect("Status", STATUS_OPTIONS, default=STATUS_OPTIONS)
        sel_cat = f2.multiselect("Category", CATEGORY_OPTIONS, default=CATEGORY_OPTIONS)
        sel_pri = f3.multiselect("Priority", PRIORITY_OPTIONS, default=PRIORITY_OPTIONS)

        filtered_df = df[
            df["status"].isin(sel_status)
            & df["category"].isin(sel_cat)
            & df["priority"].isin(sel_pri)
        ]

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Data (CSV)",
            data=csv_bytes,
            file_name="complaints_export.csv",
            mime="text/csv"
        )

        # Quick status update panel
        st.markdown("---")
        st.subheader("Update Ticket Status")
        with st.form("update_status_form"):
            u1, u2 = st.columns(2)
            target_ticket = u1.selectbox("Select Ticket ID", df["ticket_id"].tolist())
            new_status = u2.selectbox("New Status", STATUS_OPTIONS)
            new_remarks = st.text_input("Update Remarks", placeholder="Add resolution notes or action taken...")
            update_btn = st.form_submit_button("Update Ticket")

            if update_btn:
                idx = df.index[df["ticket_id"] == target_ticket].tolist()[0]
                df.at[idx, "status"] = new_status
                if new_remarks.strip():
                    df.at[idx, "remarks"] = new_remarks.strip()
                save_data(df)
                st.success(f"Ticket **{target_ticket}** updated to **{new_status}**.")
                st.rerun()


if __name__ == "__main__":
    main()
