import unittest

from prepare import clean
from tickets import load_split, train, predict


class TicketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training, cls.test = load_split()
        cls.fitted = train(cls.training)

    def test_split(self):
        self.assertEqual(len(self.test), 3257)
        self.assertFalse(set(self.training.text) & set(self.test.text))
        self.assertEqual(set(self.test.priority), {"low", "medium", "high"})
        self.assertEqual(self.test.category.nunique(), 7)

    def test_tokenization(self):
        self.assertEqual(clean("Hello! Payment NOT received. hello@example.org #343"),
                         "payment not received")

    def test_unrecognized(self):
        for text in ["", "!!!!", "1234", "qzxqzxz"]:
            result = predict(self.fitted, text)
            self.assertTrue(result["review"])
            self.assertNotIn("priority", result)

    def test_billing(self):
        result = predict(self.fitted, "My monthly invoice includes a duplicate billing charge.")
        self.assertEqual(result["category"], "Billing")
        self.assertGreater(result["category_score"], .5)

    def test_escalation(self):
        result = predict(self.fitted, "Critical service outage. Production is down for all users.")
        self.assertEqual(result["priority"], "high")
        self.assertTrue(result["review"])

    def test_model_scores_normalized(self):
        vec, models = self.fitted
        for model in models.values():
            scores = model.predict_proba(vec.transform(["invoice billing details"]))
            self.assertAlmostEqual(scores.sum(), 1.0)
