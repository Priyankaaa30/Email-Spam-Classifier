"""
preprocess.py
-------------
Text cleaning utilities for the Email Spam Classifier.
Lowercases text, strips punctuation/numbers, and removes common
English stopwords using a small built-in stopword list (no external
downloads required).
"""

import re
import string

# Compact stopword list (avoids needing nltk.download at runtime)
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd
she'll she's should shouldn't so some such than that that's the their theirs
them themselves then there there's these they they'd they'll they're they've
this those through to too under until up very was wasn't we we'd we'll we're
we've were weren't what what's when when's where where's which while who
who's whom why why's with won't would wouldn't you you'd you'll you're
you've your yours yourself yourselves
""".split())


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/numbers, remove stopwords."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)          # normalize links
    text = re.sub(r"\d+", " NUM ", text)                      # normalize numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


if __name__ == "__main__":
    sample = "CONGRATULATIONS! You have won $5,000! Click http://scam.com now!!"
    print("Before:", sample)
    print("After :", clean_text(sample))
