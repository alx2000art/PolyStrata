"""Muse-Glimmer on the Python side: the reply's own message headers (" to=self<|message|>" reasoning "<|eom|>",
"<|start|>assistant to=user<|message|>" answer "<|eot|>") parsed into reasoning and content, and a message addressed
to a tool (to=<tool name><|message|>) with an atem function_calls block parsed into tool calls."""
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, Event, OutputParser, forced_call
from serve.server import ByteTokenizer, MockEngine, Service, openai_chunks, openai_collect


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


class ToolCalls(unittest.TestCase):
    SCHEMA = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"},
        "flag": {"type": "boolean"}}}},
        {"name": "now", "parameters": {"type": "object", "properties": {}}}]

    TEXT = (" to=self<|message|>Need the weather.<|eom|>"
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">  Paris, FR  </atem:parameter>\n'
            '<atem:parameter name="days">3</atem:parameter>\n'
            '<atem:parameter name="opts">{"units": "c", "days": [1, null]}</atem:parameter>\n'
            '<atem:parameter name="flag">true</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>')

    def events(self, text, stream_tools=False, step=1):
        p = OutputParser(thinking=True, tools=self.SCHEMA, stream_tools=stream_tools, call_format="muse")
        out = []
        for i in range(0, len(text), step):
            out += p.feed(text[i:i + step])
        return out + p.finish("stop")

    def test_a_tool_call_is_parsed_however_it_arrives(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = self.events(self.TEXT, step=step)
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual(calls, [("get_weather", {
                    "city": "  Paris, FR  ", "days": 3, "opts": {"units": "c", "days": [1, None]}, "flag": True})])
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "Need the weather.")
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "")

    def test_streamed_call_events_share_one_id(self):
        evs = [e for e in self.events(self.TEXT, stream_tools=True) if e.kind.startswith("tool_")]
        self.assertEqual([e.kind for e in evs], ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(evs[0].call.id, evs[1].call.id)
        self.assertEqual(evs[0].call.id, evs[2].call.id)
        self.assertEqual(evs[0].call.name, "get_weather")

    def test_commentary_then_parallel_calls_in_separate_messages(self):
        text = (" to=commentary<|message|>Checking both.<|eom|>"
                "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                '<atem:invoke name="get_weather">\n<atem:parameter name="city">Rome</atem:parameter>\n</atem:invoke>\n'
                '</atem:function_calls><|eom|>'
                "<|start|>assistant to=now<|message|><atem:function_calls>\n"
                '<atem:invoke name="now">\n</atem:invoke>\n</atem:function_calls>')
        evs = self.events(text)
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"}), ("now", {})])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Checking both.")

    def test_a_value_may_contain_the_closing_tag(self):
        text = (" to=get_weather<|message|><atem:function_calls>\n"
                '<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">x</atem:parameter> tail</atem:parameter>\n'
                '</atem:invoke>\n</atem:function_calls>')
        calls = [(e.call.name, e.call.arguments) for e in self.events(text) if e.kind == "tool_call"]
        self.assertEqual(calls, [("get_weather", {"city": "x</atem:parameter> tail"})])

    def test_a_declared_string_keeps_json_looking_text(self):
        schema = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                                    "n": {"type": "integer"}}}}]
        text = (" to=write<|message|><atem:invoke name=\"write\">\n"
                '<atem:parameter name="path">42</atem:parameter>\n'
                '<atem:parameter name="n">42</atem:parameter>\n</atem:invoke>')
        p = OutputParser(thinking=True, tools=schema, call_format="muse")
        evs = p.feed(text) + p.finish("stop")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("write", {"path": "42", "n": 42})])

    def test_a_cut_or_malformed_call_stays_text(self):
        text = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        evs = self.events(text)
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"),
                         '<atem:function_calls>\n<atem:invoke name="get_weather">\n')

    def test_forced_call_opens_the_atem_message(self):
        one = [{"name": "get_weather"}]
        self.assertEqual(forced_call("required", one, "muse"),
                         ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n')
        self.assertEqual(forced_call({"type": "function", "function": {"name": "get_weather"}}, one, "muse"),
                         ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n')
        self.assertTrue(forced_call("required", one + [{"name": "now"}], "muse").startswith(" to=tool<|message|>"))
        self.assertIsNone(forced_call("auto", one, "muse"))


class MuseTokens(ByteTokenizer):
    SPECIALS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
    pre = "llama4"
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 256,
                   "tokenizer.ggml.eot_token_id": 260}


class ScriptEngine:
    def __init__(self, tok, script):
        self.tok, self.script, self.last = tok, tok.encode(script, parse_special=True), None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield from self.script[:max_new]


MUSE_TEMPLATE = ("{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
                 "{%- endfor -%}{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}")


class ServiceTools(unittest.TestCase):
    SCRIPT = (" to=self<|message|>Need the time.<|eom|><|start|>assistant to=now<|message|>"
              '<atem:function_calls>\n<atem:invoke name="now">\n</atem:invoke>\n</atem:function_calls><|eot|>')

    def setUp(self):
        self.tok = MuseTokens()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(MUSE_TEMPLATE, encoding="utf-8")
            self.svc = Service(ScriptEngine(self.tok, self.SCRIPT), self.tok, ChatTemplate(path), model_name="muse")
        self.assertEqual(self.svc.call_format, "muse")
        self.assertEqual(self.svc.stop_ids, {256, 260})

    def test_service_ends_at_eot_with_a_tool_call(self):
        tools = [{"name": "now", "parameters": {"type": "object", "properties": {}}}]
        out = list(self.svc.run([1, 2], True, tools, 200, {}, threading.Event()))
        calls = [x.call for k, x in out if k == "event" and isinstance(x, Event) and x.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("now", {})])
        done = [x for k, x in out if k == "done"][-1]
        self.assertEqual(done["finish"], "stop")

    def test_openai_chunks_finish_as_tool_calls(self):
        tools = [{"name": "now", "parameters": {"type": "object", "properties": {}}}]
        msg = openai_collect(openai_chunks(self.svc, {"model": "muse"}, [1, 2], True, tools, 200, threading.Event()))
        self.assertEqual(msg["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual([(c["function"]["name"], c["function"]["arguments"]) for c in msg["choices"][0]["message"]
                          ["tool_calls"]], [("now", "{}")])
        self.assertEqual(msg["choices"][0]["message"].get("reasoning_content"), "Need the time.")


class MuseVisionTokens(ByteTokenizer):
    SPECIALS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
                "<|image_start|>", "<|image_end|>", "<|patch|>"]
    pre = "llama4"
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 256,
                   "tokenizer.ggml.eot_token_id": 260}


MUSE_VISION_TEMPLATE = """
{%- macro esc(value) -%}{{- value | string | replace('<|', '< |') -}}{%- endmacro -%}
{%- macro render_content(content) -%}
    {%- if content is string -%}{{- esc(content) -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}{{- '<|patch|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}{{- esc(part.get('text', '')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{- render_content(m.content) -}}<|eot|>{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}
"""


class AnImage(unittest.TestCase):
    """Muse's template writes <|patch|> for an image; the server adds <|image_start|>, one <|patch|> per row and
    <|image_end|>, as MuseGlimmerProcessor does."""

    class FakeVision:
        def __init__(self, d):
            self.dir = Path(d)
            self.rows = self.dir / "img.sve"
            self.rows.write_bytes(b"rows")

        def encode(self, source):
            return self.rows, 3

    def prepare(self, messages):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(MUSE_VISION_TEMPLATE, encoding="utf-8")
            tok = MuseVisionTokens()
            svc = Service(MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate(path),
                          vision=self.FakeVision(d), model_name="muse")
            ids, _, _ = svc.prepare(messages, None, {})
            return tok, svc, ids

    def test_a_picture_is_wrapped_as_the_processor_writes_it(self):
        tok, svc, ids = self.prepare([{"role": "user", "content": [
            {"type": "image", "source": "x.png"}, {"type": "text", "text": "What is this?"}]}])
        start, end, pad = (tok.encode(s, parse_special=True)[0]
                           for s in ("<|image_start|>", "<|image_end|>", "<|patch|>"))
        at = ids.index(start)
        self.assertEqual(ids[at:at + 5], [start, pad, pad, pad, end])
        self.assertEqual((ids.count(pad), svc.embeddings.pad), (3, pad))
        self.assertIn("<|image_start|><|patch|><|patch|><|patch|><|image_end|>What is this?", tok.decode(ids))

    def test_text_that_spells_the_marker_stays_text(self):
        text = "the template writes <|patch|> per picture"
        tok, svc, ids = self.prepare([{"role": "user", "content": [
            {"type": "text", "text": text}, {"type": "image", "source": "x.png"}]}])
        pad = tok.encode("<|patch|>", parse_special=True)[0]
        self.assertEqual(ids.count(pad), 3)
        self.assertIn(text, tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
