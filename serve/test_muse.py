"""Muse-Glimmer on the Python side: the reply's own message headers (" to=self<|message|>" reasoning "<|eom|>",
"<|start|>assistant to=user<|message|>" answer "<|eot|>") parsed into reasoning and content."""
import unittest

from serve.frontend import OutputParser


class Reasoning(unittest.TestCase):
    def events(self, pieces, thinking=True, reason=None):
        p = OutputParser(thinking=thinking, call_format="muse")
        out = [e for piece in pieces for e in p.feed(piece)] + p.finish(reason)
        return ("".join(e.text for e in out if e.kind == "reasoning"),
                "".join(e.text for e in out if e.kind == "content"))

    def test_reasoning_then_answer(self):
        text = " to=self<|message|>Thinking about the tale.<|eom|>" \
               "<|start|>assistant to=user<|message|>Ответ: это сказка."
        self.assertEqual(self.events([text]), ("Thinking about the tale.", "Ответ: это сказка."))
        # any split of the stream, down to one character a piece
        for cut in range(len(text) + 1):
            self.assertEqual(self.events([text[:cut], text[cut:]]), ("Thinking about the tale.", "Ответ: это сказка."))
        self.assertEqual(self.events(list(text)), ("Thinking about the tale.", "Ответ: это сказка."))

    def test_an_answer_without_thinking(self):
        self.assertEqual(self.events([" to=user<|message|>Just the answer."]), ("", "Just the answer."))

    def test_commentary_then_user(self):
        text = " to=self<|message|>hmm<|eom|><|start|>assistant to=commentary<|message|>working<|eom|>" \
               "<|start|>assistant to=user<|message|>done"
        self.assertEqual(self.events(list(text)), ("hmm", "workingdone"))

    def test_thinking_off_keeps_the_reasoning_out_of_the_answer(self):
        text = " to=self<|message|>why<|eom|><|start|>assistant to=user<|message|>answer"
        self.assertEqual(self.events([text], thinking=False), ("why", "answer"))

    def test_a_reply_cut_inside_the_reasoning_is_reasoning(self):
        self.assertEqual(self.events([" to=self<|message|>partial", " thought"], reason="length"),
                         ("partial thought", ""))

    def test_a_reply_with_no_header_is_content(self):
        text = "plain text, no header at all, just a long stretch of words that goes past the header's window"
        self.assertEqual(self.events([text]), ("", text))


if __name__ == "__main__":
    unittest.main()
