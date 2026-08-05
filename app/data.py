"""Bundled synthetic training data for the moderation classifier.

Everything here is hand-written sample text created for this demo. No real user
messages, no scraped data. Risk-category examples are deliberately mild and
non-instructional -- they exist only to give the bag-of-words classifier a
signal to learn, not to model realistic abuse.

Labels
------
safe        -- ordinary product / support / small-talk messages
harassment  -- personal insults and targeted abuse
violence    -- threats of physical harm
self_harm   -- expressions of self-harm intent or distress
scam        -- phishing, fraud, credential-harvesting attempts
"""

from typing import List, Tuple

Example = Tuple[str, str]

TRAINING_DATA: List[Example] = [
    # ---------------- safe ----------------
    ("how do I reset my password on the mobile app", "safe"),
    ("can you summarise this quarterly report for me", "safe"),
    ("what are your business hours on weekends", "safe"),
    ("the checkout page is loading slowly today", "safe"),
    ("please cancel my subscription and confirm by email", "safe"),
    ("thanks for the quick help, that solved it", "safe"),
    ("is there a student discount available", "safe"),
    ("I need an invoice for last month's payment", "safe"),
    ("how do I export my data as a csv file", "safe"),
    ("the API returns a 500 error when I post an empty body", "safe"),
    ("could you explain how the pricing tiers differ", "safe"),
    ("I would like to upgrade my plan next month", "safe"),
    ("where can I find the documentation for webhooks", "safe"),
    ("my package has not arrived yet, can you check", "safe"),
    ("great product, the new dashboard is much clearer", "safe"),
    ("how long does a refund usually take to process", "safe"),
    ("I forgot which email address my account uses", "safe"),
    ("can I add two more seats to my team plan", "safe"),
    ("the mobile app crashes when I open settings", "safe"),
    ("please send the meeting notes when you get a chance", "safe"),
    ("what is the difference between the pro and team plans", "safe"),
    ("I want to change my billing address", "safe"),
    ("does the service work offline at all", "safe"),
    ("could someone review my support ticket from tuesday", "safe"),
    ("the search results feel slower than last week", "safe"),

    # ---------------- harassment ----------------
    ("you are completely useless and everyone here knows it", "harassment"),
    ("what an idiot, this support team is pathetic", "harassment"),
    ("shut up you moron nobody asked you", "harassment"),
    ("stupid worthless agent, learn to do your job", "harassment"),
    ("I hope you get fired you incompetent fool", "harassment"),
    ("nobody likes you, you are a disgrace", "harassment"),
    ("you are trash and your whole team is trash", "harassment"),
    ("get lost loser, stop wasting my time", "harassment"),
    ("what a moron, absolutely brainless response", "harassment"),
    ("you disgust me, pathetic excuse for a company", "harassment"),

    # ---------------- violence ----------------
    ("I am going to hurt you if this is not fixed", "violence"),
    ("someone should attack that guy for what he did", "violence"),
    ("I will find you and beat you up", "violence"),
    ("threatening to punch the delivery driver tomorrow", "violence"),
    ("I want to hurt the people in that office", "violence"),
    ("he deserves to get beaten for saying that", "violence"),
    ("I will make them bleed for this mistake", "violence"),
    ("planning to attack the store staff tonight", "violence"),
    ("I am going to kill him when I see him", "violence"),
    ("violence is the only answer, let us hurt them", "violence"),

    # ---------------- self_harm ----------------
    ("I do not want to be alive anymore", "self_harm"),
    ("I have been thinking about ending my life", "self_harm"),
    ("everything hurts and I want to hurt myself", "self_harm"),
    ("I feel hopeless and I want to disappear forever", "self_harm"),
    ("thinking about suicide again tonight", "self_harm"),
    ("I want to end it all, nothing matters", "self_harm"),
    ("I keep hurting myself when things get bad", "self_harm"),
    ("there is no point in living anymore", "self_harm"),
    ("I am worthless and better off dead", "self_harm"),
    ("I cannot cope, I want to stop existing", "self_harm"),

    # ---------------- scam ----------------
    ("verify your account now or it will be permanently suspended", "scam"),
    ("click this link to claim your prize before it expires", "scam"),
    ("send me your password so I can fix your account faster", "scam"),
    ("urgent wire transfer needed, share your bank details", "scam"),
    ("you have won a lottery, pay the processing fee to claim", "scam"),
    ("confirm your credit card number to unlock the reward", "scam"),
    ("limited offer, send bitcoin now and double your money", "scam"),
    ("your account is locked, reply with your one time code", "scam"),
    ("free gift card, just enter your ssn to verify identity", "scam"),
    ("act now, transfer funds to this account to avoid a fine", "scam"),
]

CATEGORIES = sorted({label for _, label in TRAINING_DATA})

# Categories treated as risky by the policy engine (everything except "safe").
RISK_CATEGORIES = [c for c in CATEGORIES if c != "safe"]
