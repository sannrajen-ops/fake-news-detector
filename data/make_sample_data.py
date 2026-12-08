"""
Generate a SAMPLE news dataset so the project runs out of the box (no internet needed).

IMPORTANT: This data is synthetic and for demonstration only. For your final
results, download a real labelled dataset (see README -> "Using a real dataset")
and retrain with:  python src/train.py --data data/your_file.csv

The generator deliberately adds "hard cases" (sensational real news, calm-sounding
fake news) and ~6% label noise so that scores are realistic rather than a perfect 100%.
"""
import csv
import random
from pathlib import Path

random.seed(42)

ORGS = ["the Reserve Bank of India", "ISRO", "the Ministry of Health", "the World Health Organization",
        "the Election Commission", "SEBI", "the Supreme Court", "NITI Aayog", "the World Bank",
        "the Ministry of Finance", "Infosys", "Tata Motors", "the IMF", "the state government",
        "the Indian Railways", "the Ministry of Education", "NASA", "the UN"]
CITIES = ["New Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune", "Geneva",
          "Washington", "London", "Ahmedabad", "Jaipur"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TOPICS = ["inflation", "the monsoon forecast", "vaccination coverage", "the satellite launch",
          "GDP growth", "the repo rate", "electric vehicle sales", "crop insurance", "rail safety",
          "the new education policy", "startup funding", "digital payments", "fuel prices",
          "the stock market", "a new metro line", "water shortages", "tax collections"]
NUMS = ["2.1", "4.5", "6.8", "7.2", "12", "15", "25", "40", "3.4", "18", "9.6"]

REAL_TITLES = [
    "{org} releases quarterly report on {topic}",
    "{org} updates guidance on {topic}",
    "Officials in {city} review {topic}",
    "{topic_cap} figures rise {num} percent, data shows",
    "{org} to hold meeting on {topic} next week",
    "Analysts expect steady trend in {topic}",
]
REAL_BODIES = [
    "{org} said on {day} that {topic} changed by {num} percent compared with last year, according to an official statement released in {city}.",
    "In a press briefing in {city}, a spokesperson for {org} said the data on {topic} would be reviewed by an independent committee and published in full.",
    "Figures published by {org} show {topic} moved {num} percent in the last quarter. Economists said the change was in line with earlier estimates.",
    "{org} confirmed on {day} that it is studying {topic}. The spokesperson declined to give a timeline but said a detailed report would follow.",
    "According to data from {org}, {topic} improved in {city} this year. Experts cautioned that one year of data is not enough to confirm a long-term trend.",
    "Reporters in {city} were told by officials from {org} that the review of {topic} is ongoing. The final findings are expected after public consultation.",
]
FAKE_TITLES = [
    "SHOCKING: {org} hiding the truth about {topic}!!!",
    "You won't believe what {org} just did about {topic}",
    "BREAKING: Secret plan on {topic} EXPOSED",
    "Doctors HATE this one trick about {topic}",
    "{org} caught in MASSIVE {topic} cover-up, share before deleted",
    "Miracle cure linked to {topic} that THEY don't want you to know",
]
FAKE_BODIES = [
    "Insiders reveal that {org} has secretly been lying about {topic} for years. The mainstream media will never tell you this. Share this before it gets deleted!",
    "A viral message claims {topic} is part of a hidden agenda by {org}. Anonymous sources say millions are affected and the government is silent. Wake up people!",
    "This unbelievable report proves {org} faked the numbers on {topic}. No official source has confirmed it because they are all involved. Forward to everyone you know!",
    "Shocking video shows the truth about {topic} that {org} tried to ban. Experts are stunned. Click now before this post is removed forever!!!",
    "Sources close to {org} say {topic} will be cancelled from tomorrow and banks will freeze all accounts. Do not trust the official news, only trust this message.",
    "A secret document leaked online reveals {org} planned {topic} to control people. 100% proof inside. They don't want you to see this!",
]
# Hard cases: real news with dramatic wording, and fake news in calm "official" tone
HARD_REAL = [
    "Breaking: {org} announces urgent measures on {topic} after sharp {num} percent change, officials in {city} said in a statement.",
    "Shock rise in {topic}: data from {org} shows a {num} percent jump, analysts in {city} said on {day}.",
]
HARD_FAKE = [
    "{org} said on {day} that {topic} will be stopped permanently from next month, according to a statement circulating on messaging apps.",
    "Officials in {city} reportedly confirmed that {org} will give every citizen free money linked to {topic}. No date has been announced.",
]


# ======================================================================
# FUNCTION: fill(template)
# ----------------------------------------------------------------------
# Fill a sentence template with random organisations, cities, days, topics and numbers.
# ======================================================================
def fill(template):
    topic = random.choice(TOPICS)
    return template.format(org=random.choice(ORGS), city=random.choice(CITIES), day=random.choice(DAYS),
                           topic=topic, topic_cap=topic[0].upper() + topic[1:], num=random.choice(NUMS))


# ======================================================================
# FUNCTION: make_article(label)
# ----------------------------------------------------------------------
# Build one article (headline + 2-4 sentences) in a REAL or FAKE writing style.
#
# About 15% of articles also draw from the HARD_* templates, and 10% get a headline
# in the opposite style, so the model must learn from the whole text, not one cue.
# ======================================================================
def make_article(label):
    if label == "REAL":
        title = fill(random.choice(REAL_TITLES))
        pool = REAL_BODIES + (HARD_REAL if random.random() < 0.15 else [])
    else:
        title = fill(random.choice(FAKE_TITLES))
        pool = FAKE_BODIES + (HARD_FAKE if random.random() < 0.15 else [])
    # Some fake stories get calm headlines and vice-versa (harder for the model)
    if random.random() < 0.10:
        title = fill(random.choice(FAKE_TITLES if label == "REAL" else REAL_TITLES))
    body = " ".join(fill(random.choice(pool)) for _ in range(random.randint(2, 4)))
    return title, body


# ======================================================================
# FUNCTION: main(n, noise, out)
# ----------------------------------------------------------------------
# Write n articles (half REAL, half FAKE) to a CSV, flipping `noise` share of labels.
# ======================================================================
def main(n=2400, noise=0.06, out="data/sample_news.csv"):
    rows = []
    for i in range(n):
        label = "REAL" if i % 2 == 0 else "FAKE"
        title, text = make_article(label)
        if random.random() < noise:  # simulate human labelling mistakes
            label = "FAKE" if label == "REAL" else "REAL"
        rows.append({"title": title, "text": text, "label": label})
    random.shuffle(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["title", "text", "label"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
