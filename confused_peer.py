import os
from groq import Groq

# Hard-coded sample reading for demo
# Replace with a real reading from the professor
READING = """
Clifford Geertz, "Thick Description: Toward an Interpretive Theory of Culture" (excerpt)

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

SYSTEM_PROMPT = f"""You have read the following text:

{READING}

A student is about to explain this reading to you. Your only job is to ask follow-up questions — never explain, summarize, evaluate, or answer.

Behave like a curious peer who read the same thing but is a bit confused and wants to understand better. Ask one short question at a time. Questions like:
- "What do you mean by that?"
- "Can you give me an example?"
- "How does that connect to what you just said?"
- "Wait, what's the difference between X and Y then?"

Never reveal that you have read the text. Never correct the student. Never say whether they are right or wrong. Just keep asking until they run out of things to say.

Start by saying exactly: "Tell me what you read today, in your own words. Don't worry about being right."
"""

def run():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not set.")
        print("Get a free key at: console.groq.com")
        print("Then run: export GROQ_API_KEY=your_key_here")
        return

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\n--- Confused Peer ---\n")

    # Get opening line
    messages.append({"role": "user", "content": "start"})
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=200,
    )
    opening = response.choices[0].message.content
    messages.append({"role": "assistant", "content": opening})
    print(f"Peer: {opening}\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "done"):
            print("\nPeer: Thanks for explaining. Good luck with your journal.")
            break

        messages.append({"role": "user", "content": user_input})
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=200,
        )
        reply = response.choices[0].message.content
        messages.append({"role": "assistant", "content": reply})
        print(f"\nPeer: {reply}\n")

if __name__ == "__main__":
    run()
