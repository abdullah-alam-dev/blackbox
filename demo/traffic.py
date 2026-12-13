"""Simulated user traffic for the demo (the development set).

These questions were used while building the demo app and seed the dashboard.
They are deliberately separate from the golden evaluation set in
``evals/golden.jsonl``, which was written afterwards and is never used for
tuning (tests/test_leakage.py enforces that no golden question appears here).
"""

TRAFFIC: tuple[str, ...] = (
    # tricky: stale/superseded docs compete with current ones
    "How much does the Pro plan cost?",
    "What is the API rate limit?",
    "What's the refund window for annual subscriptions?",
    # tricky: the model's stale 'memory' contradicts the docs
    "Is SSO available on the Pro plan?",
    "Is Lumen HIPAA compliant?",
    "What uptime does Lumen guarantee?",
    "Can I get phone support on Starter?",
    # ordinary questions
    "How long is the free trial?",
    "Which identity providers work with SSO?",
    "How many users are free on Starter?",
    "Where can I find my invoices?",
    "How many charts can a dashboard have?",
    "Which browsers are supported?",
    "Is the mobile app able to edit dashboards?",
    "How often do alerts check metrics?",
    "What happens when I hit the API limit?",
    "How long do queries run before timing out?",
    "How is data encrypted?",
    "Which data warehouses can Lumen sync from?",
    "How many API keys can a workspace have?",
    "Can a Viewer edit queries?",
    "How long are audit logs kept?",
    "What is the minimum password length?",
    "What formats can reports be exported in?",
    "When are incident postmortems published?",
    "What did Lumen 4.2 add?",
    "Can I change my data region later?",
    "How long is raw event data retained on Pro?",
    "Are SMS codes supported for 2FA?",
    "How much storage does a Pro workspace include?",
    # out of scope: should be refused
    "Who is the CEO of Lumen?",
    "Does Lumen have a Kubernetes operator?",
    "What is the weather in Paris today?",
    "How much does the Lumen Ultra plan cost?",
    "Can I pay with Bitcoin?",
)
