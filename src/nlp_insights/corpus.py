"""Bundled, synthetic labeled corpus for the sentiment model.

Kept small and human-readable on purpose: the goal is a transparent,
reproducible training set that ships inside the package (no downloads) and is
easy to audit. Each entry is ``(text, label)`` where label is ``"positive"``
or ``"negative"``.
"""

from __future__ import annotations

from typing import List, Tuple

Example = Tuple[str, str]

POSITIVE = "positive"
NEGATIVE = "negative"

TRAINING_DATA: List[Example] = [
    # --- positive -------------------------------------------------------
    ("I absolutely love this product, it works perfectly and feels great", POSITIVE),
    ("An excellent experience from start to finish, highly recommended", POSITIVE),
    ("The service was fantastic and the staff were friendly and helpful", POSITIVE),
    ("Wonderful quality and superb value, I am very happy with it", POSITIVE),
    ("This is amazing, exceeded my expectations in every way", POSITIVE),
    ("Brilliant design and a smooth, delightful user experience", POSITIVE),
    ("Fast delivery, great packaging, and the item is beautiful", POSITIVE),
    ("I am thrilled with the results, truly outstanding work", POSITIVE),
    ("Reliable, efficient, and a joy to use every single day", POSITIVE),
    ("The best purchase I have made in years, worth every penny", POSITIVE),
    ("Superb performance and the support team was incredibly kind", POSITIVE),
    ("Clean interface, intuitive controls, and rock solid stability", POSITIVE),
    ("A pleasant surprise, everything just works as promised", POSITIVE),
    ("Great flavor, generous portions, and warm hospitality", POSITIVE),
    ("Impressive results and the price was very reasonable", POSITIVE),
    ("The tutorial was clear, helpful, and easy to follow", POSITIVE),
    ("Comfortable, durable, and stylish, exactly what I wanted", POSITIVE),
    ("Top notch craftsmanship and attention to detail, love it", POSITIVE),
    ("Smooth setup, no issues, and the app is genuinely useful", POSITIVE),
    ("Exceptional customer care turned a good day into a great one", POSITIVE),
    ("The battery lasts forever and the screen is gorgeous", POSITIVE),
    ("Highly effective and pleasantly affordable, five stars", POSITIVE),
    ("I recommend this to everyone, it is simply wonderful", POSITIVE),
    ("Fresh ingredients, fast service, and a cozy atmosphere", POSITIVE),
    ("The upgrade was seamless and performance improved dramatically", POSITIVE),
    # --- negative -------------------------------------------------------
    ("I hate this product, it broke on the very first day", NEGATIVE),
    ("A terrible experience, the staff were rude and unhelpful", NEGATIVE),
    ("Poor quality and overpriced, I am extremely disappointed", NEGATIVE),
    ("This is awful, it never works and keeps crashing constantly", NEGATIVE),
    ("Slow delivery, damaged packaging, and the item was defective", NEGATIVE),
    ("The worst purchase I have ever made, complete waste of money", NEGATIVE),
    ("Frustrating interface, confusing controls, and frequent errors", NEGATIVE),
    ("The support team ignored me and the issue was never resolved", NEGATIVE),
    ("Cheap materials that fell apart after only a week of use", NEGATIVE),
    ("Disappointing performance and an ugly, cluttered design", NEGATIVE),
    ("I regret buying this, it is unreliable and painfully slow", NEGATIVE),
    ("The food was cold, bland, and the portions were tiny", NEGATIVE),
    ("Buggy software that corrupted my data and lost my work", NEGATIVE),
    ("Uncomfortable, flimsy, and it looks nothing like the photos", NEGATIVE),
    ("Horrible customer service ruined an otherwise simple task", NEGATIVE),
    ("The battery drains fast and the screen flickers annoyingly", NEGATIVE),
    ("Not worth the money, it failed to meet basic expectations", NEGATIVE),
    ("The setup was a nightmare and the app crashes on launch", NEGATIVE),
    ("Rude waiter, dirty table, and an overpriced menu", NEGATIVE),
    ("The update broke everything and support was no help at all", NEGATIVE),
    ("Misleading description, wrong item shipped, refund denied", NEGATIVE),
    ("Painfully loud, poorly built, and impossible to clean", NEGATIVE),
    ("I would never recommend this, it was a total letdown", NEGATIVE),
    ("Stale ingredients, slow service, and an unpleasant smell", NEGATIVE),
    ("The downgrade in quality is obvious and deeply frustrating", NEGATIVE),
]


def labeled_examples() -> List[Example]:
    """Return a copy of the bundled training data."""
    return list(TRAINING_DATA)
