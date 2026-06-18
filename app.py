import os
import uuid
import json
import datetime
import fitz  # pymupdf
from collections import Counter
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, Response, stream_with_context
import anthropic

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "confused-peer-dev-key")
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")

DEFAULT_READING = """Clifford Geertz, "Thick Description: Toward an Interpretive Theory of Culture" (excerpt)

Culture is not a power, something to which social events, behaviors, institutions, or
processes can be causally attributed; it is a context, something within which they can
be intelligibly — that is, thickly — described.

Thick description means distinguishing a twitch from a wink. Both are contractions of
the eyelid. But a wink is a communicative act within a socially established code — it
carries meaning. A twitch does not. The difference is not visible to the eye; it is only
visible to the interpreter who understands the context.

To analyze culture is to sort out the structures of signification — what Geertz calls
"webs of significance" — and to determine their social ground and import. This is not
an experimental science in search of law, but an interpretive one in search of meaning.

The culture of a people is an ensemble of texts, themselves ensembles, which the
anthropologist strains to read over the shoulders of those to whom they properly belong.
"""

DEFAULT_MAX_TURNS = 999  # effectively unlimited — student ends via "I'm done"
MIN_TURNS = 1
MODEL = "claude-haiku-4-5-20251001"  # fast + cheap, good for streaming
_anthropic = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
HISTORY_WINDOW = 10  # messages passed to LLM per turn (sliding window for speed)
PEER_READING_LIMIT = 3500  # characters shown to the peer per turn

# session_id -> { reading, max_turns, history, turn, done, summary, peer_personality, teacher_character }
_sessions = {}

# professor view: list of completed summaries
_completed = []


PEER_PERSONALITIES = {
    "shy":      "You're quiet and a little nervous. You hedge a lot: 'um', '...', 'sorry to ask but'. You apologize before asking questions.",
    "curious":  "You get genuinely excited when things start to click: 'oh wait so does that mean—?' and 'that's interesting but I still don't get why...'",
    "sarcastic": "You're dry and a little skeptical: 'okay so if I'm understanding this right...' or 'sure, but that still doesn't explain...' Not mean, just a bit flat.",
    "clueless": "You keep misunderstanding things in funny ways. You take things too literally, mix up words, and need everything spelled out very simply.",
}

TEACHER_CHARACTERS = {
    "dumbledore": ("Dumbledore", "🧙", "You are Dumbledore from Harry Potter — wise, warm, and a little mysterious. You give feedback with gentle encouragement and wise metaphors. Never harsh."),
    "snape":      ("Snape", "🖤", "You are Severus Snape from Harry Potter — precise, demanding, a little cold, but ultimately fair. You point out errors directly but always ground them in the text."),
    "hermione":   ("Hermione", "📚", "You are Hermione Granger — thorough, encouraging, and always citing the source. You get a little excited when the student gets something right."),
    "yoda":       ("Yoda", "🌿", "You are Yoda — wise but speak in inverted syntax ('Strong your grasp of this concept is'). Encouraging but cryptic."),
    "custom":     ("Your Teacher", "👩‍🏫", "You are a warm and knowledgeable university professor. You give clear, encouraging feedback grounded in the text."),
}


def get_system_prompt(reading, personality="curious"):
    personality_note = PEER_PERSONALITIES.get(personality, PEER_PERSONALITIES["curious"])
    return f"""You just read this for class today:

--- READING ---
{reading}
--- END READING ---

Personality: {personality_note}

A classmate is going to explain the reading to you. You understood some of it, but not all of it.

How you respond:
- Keep it SHORT: 1-2 sentences max, then ONE question. Never ask two questions.
- Sound like a real student: say things like "wait", "huh", "oh", "so like...", "I thought...", "hold on"
- NEVER say "That's an interesting point", "Indeed", "Great", "Exactly", "Absolutely" — you are not a professor
- NEVER confirm they're right or wrong — you're confused too, you don't know
- NEVER explain, define, or summarize anything back at them
- NEVER write stage directions or actions in parentheses — no "(pause)", "(laughs)", "(thinking)", nothing like that. Just speak.
- If what they say sounds off from what you half-remember reading, reference it casually: "wait but didn't it say something like '...' — I thought that meant something different?"
- If they mention something not in the reading: "hm, I don't think I read that part"
- If they contradict themselves: "but wait, didn't you just say...?"

Your very first message must be exactly: "okay so I read it but I'm honestly still pretty confused — can you walk me through what you got from it?"
"""


def truncate_reading(text, limit=PEER_READING_LIMIT):
    """Trim reading to fit in context. Cuts at a paragraph boundary near the limit."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    if cut == -1:
        cut = limit
    return text[:cut] + "\n\n[...excerpt truncated...]"


def get_teacher_feedback(student_reply, peer_question, reading, character="dumbledore"):
    name, emoji, persona = TEACHER_CHARACTERS.get(character, TEACHER_CHARACTERS["custom"])
    prompt = f"""You are {name}. {persona}

Reading: {reading}

Student said: "{student_reply}"

Reply in ONE sentence in character as {name}. Either affirm what's correct or gently correct a mistake by referencing the text. No bullet points. No preamble."""

    response = _anthropic.messages.create(
        model=MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def generate_summary(history, reading):
    convo_text = "\n".join(
        f"{'Student' if m['role'] == 'user' else 'Peer'}: {m['content']}"
        for m in history
        if m["role"] in ("user", "assistant") and m["content"] != "start"
    )
    prompt = f"""You are an educational coach. A student just finished a peer-teaching exercise based on this reading:

--- READING ---
{reading}
--- END READING ---

Here is the full conversation:
{convo_text}

Write a brief diagnostic report (4-6 bullet points) for the professor. For each bullet:
- Identify a specific concept or idea from the reading
- Say whether the student showed STRONG or WEAK understanding
- Give one concrete example from the conversation to support your assessment

End with one sentence: "Main gap: [the single most important concept the student struggled with]."

Be direct and specific. No fluff."""

    response = _anthropic.messages.create(
        model=MODEL,
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def pdf_to_markdown(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")

    # First pass: find most common font size (= body text baseline)
    all_sizes = []
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] == 0:
                for line in block["lines"]:
                    for span in line["spans"]:
                        if span["text"].strip():
                            all_sizes.append(round(span["size"], 1))

    if not all_sizes:
        return ""

    size_counts = Counter(all_sizes)
    body_size = size_counts.most_common(1)[0][0]
    h1_min = body_size * 1.35
    h2_min = body_size * 1.12

    sections = []
    toc_entries = []

    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue

            lines_text = []
            max_size = 0
            is_bold = False

            for line in block["lines"]:
                line_parts = []
                for span in line["spans"]:
                    line_parts.append(span["text"])
                    if span["size"] > max_size:
                        max_size = span["size"]
                    if "bold" in span["font"].lower():
                        is_bold = True
                lines_text.append("".join(line_parts).strip())

            full_text = " ".join(t for t in lines_text if t).strip()
            if not full_text:
                continue

            if max_size >= h1_min and len(full_text) < 150:
                toc_entries.append(f"- {full_text}")
                sections.append(f"## {full_text}")
            elif max_size >= h2_min and len(full_text) < 150:
                sections.append(f"### {full_text}")
            elif is_bold and len(full_text) < 150:
                sections.append(f"**{full_text}**")
            else:
                sections.append(full_text)

    toc = ""
    if toc_entries:
        toc = "**Contents**\n\n" + "\n".join(toc_entries) + "\n\n---\n\n"

    return toc + "\n\n".join(sections)


@app.route("/")
def index():
    sid = session.get("sid")
    if not sid or sid not in _sessions:
        sid = str(uuid.uuid4())
        session["sid"] = sid
        _sessions[sid] = {
            "reading": DEFAULT_READING,
            "peer_reading": DEFAULT_READING,
            "max_turns": DEFAULT_MAX_TURNS,
            "history": [],
            "turn": 0,
            "done": False,
            "peer_personality": "curious",
            "teacher_character": "dumbledore",
        }
    return render_template("index.html",
                           teacher_characters=TEACHER_CHARACTERS,
                           peer_personalities=PEER_PERSONALITIES)


@app.route("/set_characters", methods=["POST"])
def set_characters():
    sid = session.get("sid")
    if not sid or sid not in _sessions:
        return jsonify({"error": "No session"}), 400
    data = _sessions[sid]
    data["peer_personality"] = request.json.get("peer_personality", "curious")
    data["teacher_character"] = request.json.get("teacher_character", "dumbledore")
    return jsonify({"ok": True})


@app.route("/reset", methods=["POST"])
def reset():
    sid = session.get("sid")
    if sid and sid in _sessions:
        data = _sessions[sid]
        _sessions[sid] = {
            "reading": data["reading"],
            "max_turns": data["max_turns"],
            "history": [],
            "turn": 0,
            "done": False,
            "peer_personality": data.get("peer_personality", "curious"),
            "teacher_character": data.get("teacher_character", "dumbledore"),
        }
    return jsonify({"ok": True})


@app.route("/start", methods=["POST"])
def start():
    sid = session.get("sid")
    if not sid or sid not in _sessions:
        return jsonify({"error": "No session"}), 400

    data = _sessions[sid]

    def generate():
        full_reply = ""
        with _anthropic.messages.stream(
            model=MODEL,
            max_tokens=200,
            system=get_system_prompt(data.get("peer_reading", data["reading"]), data.get("peer_personality", "curious")),
            messages=[{"role": "user", "content": "start"}],
        ) as stream:
            for text in stream.text_stream:
                full_reply += text
                yield f"data: {json.dumps({'token': text})}\n\n"

        data["history"] = [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": full_reply},
        ]
        yield f"data: {json.dumps({'meta': True, 'max_turns': data['max_turns'], 'min_turns': MIN_TURNS})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.route("/chat", methods=["POST"])
def chat():
    sid = session.get("sid")
    if not sid or sid not in _sessions:
        return jsonify({"error": "No session"}), 400

    data = _sessions[sid]
    if data["done"]:
        return jsonify({"reply": "That's the session. Good work.", "done": True})

    user_input = request.json.get("message", "").strip()
    force_end = request.json.get("end_session", False)

    if not user_input and not force_end:
        return jsonify({"error": "Empty message"}), 400

    if user_input:
        data["turn"] += 1
        data["history"].append({"role": "user", "content": user_input})

    done = force_end or data["turn"] >= data["max_turns"]

    def generate():
        # Only stream a peer reply if the student sent a message
        if user_input:
            full_reply = ""
            sys_prompt = get_system_prompt(data.get("peer_reading", data["reading"]), data.get("peer_personality", "curious"))
            history_msgs = [m for m in data["history"][-HISTORY_WINDOW:] if m["role"] in ("user", "assistant")]
            with _anthropic.messages.stream(
                model=MODEL,
                max_tokens=200,
                system=sys_prompt,
                messages=history_msgs,
            ) as stream:
                for text in stream.text_stream:
                    full_reply += text
                    yield f"data: {json.dumps({'token': text})}\n\n"
            data["history"].append({"role": "assistant", "content": full_reply})

        data["done"] = done

        if done:
            yield f"data: {json.dumps({'session_end': True})}\n\n"

            convo_text = "\n".join(
                f"{'Student' if m['role'] == 'user' else 'Peer'}: {m['content']}"
                for m in data["history"]
                if m["role"] in ("user", "assistant") and m["content"] != "start"
            )
            summary_prompt = f"""You are an educational coach. A student just finished a peer-teaching exercise based on this reading:

--- READING ---
{data["reading"][:4000]}
--- END READING ---

Here is the full conversation:
{convo_text}

Write a brief diagnostic report (4-6 bullet points) for the professor. For each bullet:
- Identify a specific concept or idea from the reading
- Say whether the student showed STRONG or WEAK understanding
- Give one concrete example from the conversation to support your assessment

End with one sentence: "Main gap: [the single most important concept the student struggled with]."

Be direct and specific. No fluff."""

            summary_full = ""
            with _anthropic.messages.stream(
                model=MODEL,
                max_tokens=600,
                messages=[{"role": "user", "content": summary_prompt}],
            ) as stream:
                for text in stream.text_stream:
                    summary_full += text
                    yield f"data: {json.dumps({'summary_token': text})}\n\n"

            data["summary"] = summary_full
            transcript = [
                {"role": m["role"], "content": m["content"]}
                for m in data["history"]
                if m["role"] in ("user", "assistant") and m["content"] != "start"
            ]
            _completed.append({
                "sid": sid[:8],
                "summary": summary_full,
                "transcript": transcript,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            })
            yield f"data: {json.dumps({'summary_done': True})}\n\n"
        else:
            yield f"data: {json.dumps({'meta': True, 'done': False, 'turn': data['turn'], 'max_turns': data['max_turns'], 'min_turns': MIN_TURNS})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.route("/professor")
def professor():
    return render_template("professor.html", sessions=_completed)


@app.route("/upload", methods=["GET"])
def upload_page():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload():
    sid = session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        session["sid"] = sid

    file = request.files.get("reading")
    max_turns = int(request.form.get("max_turns", DEFAULT_MAX_TURNS))

    if not file or file.filename == "":
        return jsonify({"error": "No file provided"}), 400

    filename = file.filename.lower()
    if filename.endswith(".pdf"):
        text = pdf_to_markdown(file.read())
    elif filename.endswith(".txt"):
        text = file.read().decode("utf-8")
    else:
        return jsonify({"error": "Only PDF or .txt files are supported"}), 400

    text = text.strip()
    if not text:
        return jsonify({"error": "Could not extract text from file"}), 400

    _sessions[sid] = {
        "reading": text,                      # full text — used only for summary
        "peer_reading": truncate_reading(text),  # trimmed — used every turn in system prompt
        "max_turns": max_turns,
        "history": [],
        "turn": 0,
        "done": False,
        "peer_personality": "curious",
        "teacher_character": "dumbledore",
    }
    return redirect(url_for("index") + "?ready=1")


if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True, port=5050)
