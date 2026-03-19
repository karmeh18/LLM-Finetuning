"""
generate_sample_data.py
-----------------------
Generates a realistic text classification dataset for fine-tuning BERT.

Task: Classify customer feedback into 4 categories:
    0 - Complaint        (negative experience, problem reported)
    1 - Compliment       (positive experience, praise)
    2 - Enquiry          (question, information request)
    3 - Suggestion       (improvement idea, feature request)

Run:
    python data/generate_sample_data.py
"""

import os
import random
import pandas as pd

random.seed(42)

SAMPLES = {
    0: [  # Complaints
        "My flight was delayed by 4 hours and no one gave us any updates.",
        "The baggage handling was terrible, my suitcase arrived damaged.",
        "Staff at the check-in desk were rude and unhelpful.",
        "I waited over an hour on hold just to change my booking.",
        "The model predictions have been completely wrong for three weeks.",
        "Data is missing from the dashboard and nobody has fixed it.",
        "The system crashed during peak hours and we lost all the records.",
        "Reports are taking 20 minutes to load which is completely unacceptable.",
        "We were not informed about the gate change and missed our flight.",
        "The AI recommendations have been flagging false positives constantly.",
        "My account was locked and support took days to respond.",
        "The app keeps crashing on iOS 17 since the last update.",
        "Booking confirmation never arrived despite successful payment.",
        "The refund was promised two weeks ago and still has not appeared.",
        "Customer service gave me three different answers to the same question.",
        "The seat I paid extra for was given to someone else.",
        "In-flight wifi was advertised but completely non-functional.",
        "The meal option I pre-ordered was not available on the flight.",
        "Ground staff were dismissive when I raised my accessibility requirements.",
        "The new dashboard update removed features we relied on daily.",
        "Prediction accuracy has dropped significantly since the model was updated.",
        "I submitted a bug report two months ago and have had no response.",
        "The automated check-in machine rejected my passport three times.",
        "There is a data discrepancy between the two reports you sent us.",
        "The chatbot could not understand my question and kept looping.",
    ],
    1: [  # Compliments
        "The crew were absolutely wonderful, especially on the overnight flight.",
        "Check-in was smooth and the staff went above and beyond to help.",
        "The model accuracy has improved dramatically since the last release.",
        "Our data scientist presented the findings brilliantly to the board.",
        "Boarding was the fastest I have experienced at this airport.",
        "The new dashboard design is clean, intuitive and saves us hours.",
        "The support team resolved our issue within 30 minutes — outstanding.",
        "The AI recommendation engine has noticeably improved our conversion rate.",
        "Cabin crew were attentive, professional, and made the journey enjoyable.",
        "The automated alerts caught a system issue before it became critical.",
        "I am genuinely impressed by the responsiveness of the technical team.",
        "The training session was well-structured and the trainer was excellent.",
        "Processing time has halved since you deployed the new pipeline.",
        "The mobile app redesign is a massive improvement over the old version.",
        "Lounge facilities were exceptional — comfortable, quiet, and well-stocked.",
        "The pilot made a perfect landing in very difficult weather conditions.",
        "Our analyst praised the clarity and depth of the automated reports.",
        "The onboarding experience was seamless — we were up and running in a day.",
        "Response time from the API has improved from 800ms to under 100ms.",
        "The team demonstrated exceptional professionalism throughout the project.",
        "Ground crew handled a complex rebooking situation with great efficiency.",
        "The real-time anomaly detection has already saved us from two incidents.",
        "I was impressed by how quickly the model adapted to our new data.",
        "The documentation is thorough, clear, and very easy to follow.",
        "Excellent service from start to finish — will definitely use again.",
    ],
    2: [  # Enquiries
        "Can you tell me what the baggage allowance is for business class?",
        "How do I access the API documentation for the new endpoint?",
        "What is the process for requesting a refund on a cancelled flight?",
        "Could you explain how the model scoring works in plain English?",
        "Is it possible to export the dashboard data to an Excel file?",
        "What are the supported file formats for document ingestion?",
        "How long does the model retraining process typically take?",
        "What is the check-in deadline for international departures?",
        "Can I add an extra bag to my booking after check-in is open?",
        "Which cloud regions is the system currently deployed in?",
        "Do you support single sign-on integration with Azure Active Directory?",
        "What is the data retention policy for uploaded documents?",
        "How does the recommendation algorithm decide what to surface?",
        "Is there a sandbox environment available for integration testing?",
        "What happens to my booking if my connecting flight is cancelled?",
        "Can the system handle non-English language documents?",
        "What is the SLA for priority support tickets?",
        "How frequently are the prediction models retrained on new data?",
        "Is there a mobile app available for Android as well as iOS?",
        "What security certifications does the platform currently hold?",
        "Can you clarify what the confidence score in the output represents?",
        "How do I set up automated email alerts for threshold breaches?",
        "What is the maximum file size supported for PDF uploads?",
        "How many users can access the platform under our current licence?",
        "Is the historical data available for the past five years?",
    ],
    3: [  # Suggestions
        "It would be great if you could add dark mode to the dashboard.",
        "A bulk upload feature for documents would save the team significant time.",
        "Consider adding a confidence threshold filter to the predictions view.",
        "It would help to have email notifications when a model retraining completes.",
        "Please add the ability to schedule reports for automatic weekly delivery.",
        "A comparison view showing two model versions side by side would be very useful.",
        "The boarding process would be faster if you used separate queues by row.",
        "Could you add a mobile-friendly version of the analytics dashboard?",
        "It would be helpful to flag predictions with low confidence differently.",
        "Adding keyboard shortcuts to the dashboard would improve productivity.",
        "A changelog page showing recent system updates would help us track changes.",
        "Consider offering a trial period before commitment to the annual plan.",
        "An undo button for accidental deletions in the document manager would help.",
        "Priority boarding for families with young children would reduce stress.",
        "It would be useful to export confusion matrix results as a PDF report.",
        "Allowing custom date ranges in the analytics view would add flexibility.",
        "A progress bar during long model training jobs would reduce uncertainty.",
        "Consider adding role-based access control for different team members.",
        "A drag-and-drop interface for uploading multiple documents would be faster.",
        "It would be great to have an API rate limit dashboard for monitoring usage.",
        "Adding a search function to the document library would save a lot of time.",
        "Please consider offering regional data hosting options for GDPR compliance.",
        "A template library for common report formats would speed up our workflow.",
        "It would be helpful to include tooltips explaining each metric on hover.",
        "Consider adding a webhook option so we can trigger pipelines from our system.",
    ],
}

LABEL_NAMES = {0: "complaint", 1: "compliment", 2: "enquiry", 3: "suggestion"}


def build_dataframe() -> pd.DataFrame:
    rows = []
    for label, texts in SAMPLES.items():
        for text in texts:
            rows.append({"text": text, "label": label, "label_name": LABEL_NAMES[label]})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def split_and_save(df: pd.DataFrame, out_dir: str) -> None:
    n = len(df)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df   = df.iloc[train_end:val_end]
    test_df  = df.iloc[val_end:]

    os.makedirs(out_dir, exist_ok=True)
    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val.csv"),   index=False)
    test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    print(f"Dataset created in '{out_dir}':")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(test_df)} samples")
    print(f"\nLabel distribution (train):")
    for label, name in LABEL_NAMES.items():
        count = (train_df["label"] == label).sum()
        print(f"  {label} ({name}): {count}")


if __name__ == "__main__":
    df = build_dataframe()
    split_and_save(df, out_dir=os.path.dirname(__file__))
    print("\nDone. Run:  python train.py --epochs 3")
