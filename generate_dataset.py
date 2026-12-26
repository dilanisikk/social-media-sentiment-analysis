import re
import numpy as np
import pandas as pd

SEED = 42
N = 1000
rng = np.random.default_rng(SEED)

# ---------- 1. Vocabulary ----------
POS_ADJ = ["great", "amazing", "awesome", "excellent", "fantastic",
           "wonderful", "perfect", "brilliant"]
POS_VERB = ["love", "recommend", "enjoy", "adore"]
NEG_ADJ = ["awful", "terrible", "horrible", "useless", "annoying",
           "bad", "disappointing", "broken"]
NEG_VERB = ["hate", "regret", "despise"]
POS_WORDS = POS_ADJ + POS_VERB          # keyword lists used for feature extraction
NEG_WORDS = NEG_ADJ + NEG_VERB
NEGATION_WORDS = ["not", "no", "never", "nobody", "nothing", "can't", "don't",
                  "won't", "isn't", "didn't", "doesn't"]

TOPICS = ["the new phone", "this restaurant", "the latest update", "the concert",
          "customer service", "the new movie", "this coffee shop", "the delivery",
          "the game patch", "the hotel", "the airline", "this laptop",
          "the app", "the new album", "the train service", "this headset"]

POS_TEMPLATES = [
    "I {v} {t}!",
    "{t} is {a1}, a really {a2} experience.",
    "Just tried {t}. Honestly {a1}.",
    "{a1} job on {t}, I {v} it to everyone.",
    "Can't stop talking about {t}, {a1} and {a2}!",
]
NEG_TEMPLATES = [
    "I {v} {t}.",
    "{t} is {a1}. The whole experience was {a2}, never again.",
    "Waited two hours for {t} and it was {a1}. Absolutely {a2}.",
    "{t} keeps failing. Totally {a1}.",
    "Seriously, {t} is {a1} this year. {a2} support too.",
]
NEU_TEMPLATES = [
    "Trying {t} today.",
    "Has anyone used {t} before?",
    "{t} opens at 9 am tomorrow.",
    "Reading about {t} on the news.",
    "Here is my review of {t}, full post on the blog.",
    "{t} will be available next week according to the announcement.",
]
# Sarcasm: positive words, negative meaning
SARCASM_TEMPLATES = [
    "Oh {a1}, {t} crashed again.",
    "{a1}, another delay from {t}. Just {a2}.",
]
# Negative complaint with no explicit keyword (long story)
SILENT_NEG = [
    "Ordered {t} three weeks ago, still nothing. Called support twice, they keep "
    "transferring me to another department and nobody gives a straight answer.",
    "Paid for {t} and it stopped working after one day. Sent four emails, no reply, "
    "and the store says it is not their responsibility.",
]
FILLERS = ["", "", " #monday", " #tech", " lol", " Thoughts?",
           " Posting this from the bus.", " Will update later."]


def fill(template, adj, verb, topic):
    a = rng.choice(adj, size=2, replace=False)
    s = template.format(a1=a[0], a2=a[1], v=rng.choice(verb), t=topic)
    return s[0].upper() + s[1:]


def make_post(label):
    topic = rng.choice(TOPICS)
    r = rng.random()
    if label == "Positive":
        if r < 0.08:                          # noise: positive, no keyword
            text = fill(rng.choice(NEU_TEMPLATES), POS_ADJ, POS_VERB, topic) + " Pleasantly surprised."
        elif r < 0.15:                        # mixed: positive + one negative word
            text = fill(rng.choice(POS_TEMPLATES), POS_ADJ, POS_VERB, topic) + \
                   f" The queue was {rng.choice(NEG_ADJ)} though."
        elif r < 0.23:                        # negated negative = positive ("not bad")
            text = f"Not bad at all, {topic} really surprised me."
        else:
            text = fill(rng.choice(POS_TEMPLATES), POS_ADJ, POS_VERB, topic)
    elif label == "Negative":
        if r < 0.10:                          # noise: sarcasm
            text = fill(rng.choice(SARCASM_TEMPLATES), POS_ADJ, POS_VERB, topic)
        elif r < 0.22:                        # long complaint, no keyword
            text = fill(rng.choice(SILENT_NEG), NEG_ADJ, NEG_VERB, topic)
        else:
            text = fill(rng.choice(NEG_TEMPLATES), NEG_ADJ, NEG_VERB, topic)
            if rng.random() < 0.4:            # rants tend to be longer
                text += " I contacted them three times and nobody answered."
            if rng.random() < 0.3:
                text += " Don't buy it."
    else:  # Neutral
        text = fill(rng.choice(NEU_TEMPLATES), POS_ADJ, POS_VERB, topic)
        if r < 0.10:
            text += f" Some say it is {rng.choice(POS_ADJ)}."
        elif r < 0.20:
            text += f" Some say it is {rng.choice(NEG_ADJ)}."
        elif r < 0.30:                        # news-style long informative post
            text += (" The company shared the full schedule, pricing details and"
                     " a list of supported regions in today's press release.")
        elif r < 0.38:                        # neutral uncertainty with negation
            text += " Not sure what to think yet."
    text += rng.choice(FILLERS)
    # Emotional emphasis: exclamation marks are common in positive and
    # angry posts, rare in neutral ones.
    p_emph = {"Positive": 0.45, "Negative": 0.30, "Neutral": 0.05}[label]
    if rng.random() < p_emph:
        text = text.rstrip(".") + rng.choice(["!", "!!", "!!!"])
    return text


def count_keywords(text, vocab):
    tokens = re.findall(r"[a-z']+", text.lower())
    return sum(t in vocab for t in tokens)


def make_followers(label):
    # Log-normal: most users are small, a few are influencers.
    # Neutral posts are often shared by news / brand accounts (more followers).
    if label == "Neutral" and rng.random() < 0.35:
        return int(rng.lognormal(mean=9.5, sigma=1.0))   # news / brand account
    mu = {"Positive": 6.6, "Neutral": 6.5, "Negative": 6.2}[label]
    return int(rng.lognormal(mean=mu, sigma=1.3))


# ---------- 2. Build dataset ----------
CLASS_PROBS = {"Neutral": 0.45, "Positive": 0.35, "Negative": 0.20}
labels = rng.choice(list(CLASS_PROBS), size=N, p=list(CLASS_PROBS.values()))

rows = []
for i, lab in enumerate(labels, start=1):
    text = make_post(lab)
    rows.append({
        "post_id": i,
        "post_text": text,
        "text_length": len(text),
        "positive_keyword_count": count_keywords(text, POS_WORDS),
        "negative_keyword_count": count_keywords(text, NEG_WORDS),
        "exclamation_count": text.count("!"),
        "negation_count": count_keywords(text, NEGATION_WORDS),
        "followers_count": make_followers(lab),
        "sentiment": lab,
    })
df = pd.DataFrame(rows)

# ---------- 3. Real-world imperfections ----------
# 3a. Label noise (~4%): annotator mistakes
flip_idx = rng.choice(N, size=int(0.04 * N), replace=False)
for i in flip_idx:
    others = [c for c in CLASS_PROBS if c != df.at[i, "sentiment"]]
    df.at[i, "sentiment"] = rng.choice(others)

# 3b. Missing followers_count (~3%): private / deleted accounts
nan_idx = rng.choice(N, size=int(0.03 * N), replace=False)
df["followers_count"] = df["followers_count"].astype("float")
df.loc[nan_idx, "followers_count"] = np.nan

# 3c. Extreme outliers (~1%): celebrity / bot accounts
out_idx = rng.choice(np.setdiff1d(np.arange(N), nan_idx), size=10, replace=False)
df.loc[out_idx, "followers_count"] = rng.integers(2_000_000, 15_000_000, size=10)

df["followers_count"] = df["followers_count"].astype("Int64")

# ---------- 4. Save to Excel ----------
OUTPUT_FILE = "social_media_sentiment_dataset.xlsx"

data_dictionary = pd.DataFrame([
    ["post_id", "Integer", "Unique identifier of the post", "-"],
    ["post_text", "Text", "Raw social media post (used only to extract features, not fed to the model)", "-"],
    ["text_length", "Integer (feature)", "Number of characters in the post", "Text length"],
    ["positive_keyword_count", "Integer (feature)", "Number of positive sentiment keywords in the post", "Presence of keywords"],
    ["negative_keyword_count", "Integer (feature)", "Number of negative sentiment keywords in the post", "Presence of keywords"],
    ["exclamation_count", "Integer (feature)", "Number of exclamation marks (emotional intensity)", "Additional feature"],
    ["negation_count", "Integer (feature)", "Number of negation words (not, never, nobody, don't ...)", "Additional feature"],
    ["followers_count", "Integer (feature)", "Follower count of the posting user; contains missing values and outliers", "User's followers count"],
    ["sentiment", "Categorical (label)", "Positive / Negative / Neutral (imbalanced)", "Label"],
], columns=["Column", "Type", "Description", "Project requirement"])


def save_excel(df, path):
    from openpyxl.styles import Font, PatternFill, Alignment

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Dataset", index=False)
        data_dictionary.to_excel(writer, sheet_name="Data Dictionary", index=False)

        widths = {"Dataset": [9, 95, 12, 22, 22, 18, 15, 16, 12],
                  "Data Dictionary": [24, 20, 80, 24]}
        for name, ws in writer.sheets.items():
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="305496")
                cell.alignment = Alignment(horizontal="center")
            ws.freeze_panes = "A2"
            for i, w in enumerate(widths[name]):
                ws.column_dimensions[chr(65 + i)].width = w


if __name__ == "__main__":
    save_excel(df, OUTPUT_FILE)
    print(f"Saved {len(df)} rows to {OUTPUT_FILE}\n")
    print(df.head(10).to_string())
    print("\nClass distribution:\n", df["sentiment"].value_counts())
    print("\nMissing values:\n", df.isna().sum())
