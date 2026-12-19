"""Extract explicit personal facts. Store only user-declared facts, never model guesses."""
import re

PATTERNS = [
    ('name', r'\bmy name is\s+([a-z][a-z -]{0,35}?)(?=\s+and\b|[.,!?]|$)'),
    ('favorite_programming_language', r'\bmy favou?rite programming language is\s+([a-z+#.0-9-]+)'),
    ('favorite_programming_language', r'\b(?:i prefer|i now prefer|i prefer using)\s+(python|java|javascript|typescript|go|rust|c\+\+|c#)\b'),
    ('order_id', r'\b(ORD[- ]?\d{4})\b'),
    ('notification_preference', r'\bi prefer\s+(email|sms|text|phone)\s+notifications?'),
]

def extract_facts(text):
    found = {}
    for key, pattern in PATTERNS:
        m = re.search(pattern, text, re.I)
        if m:
            value = m.group(1).strip().rstrip('.,!?')
            if key == 'order_id': value = value.upper().replace(' ', '-')
            found[key] = value
    return found

def memory_question(q):
    low = q.lower()
    return any(x in low for x in ('what is my name', "what's my name", 'what was my name',
        'what is my favorite', 'what is my favourite', 'what programming language',
        'what language do i prefer', 'what did i tell you', 'what was my order number',
        'what is my order number', 'remember about me', 'remember my', 'summarize our conversation',
        'summarise our conversation', 'what did we discuss', 'what do you know about me'))