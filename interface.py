"""
TakeMeter Interface — Groq-Powered (Stretch Feature)
A Gradio app that classifies NBA posts using Groq's llama-3.3-70b-versatile.
No local GPU or fine-tuned model required.

Requirements:
    pip install gradio groq python-dotenv

Setup:
    cp .env.example .env
    # Add your Groq key to .env

Usage:
    python src/interface.py
    Then open http://localhost:7860 in your browser.
"""

import json
import os

from dotenv import load_dotenv
load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"

LABEL_COLORS = {
    "analysis": "#27ae60",
    "hot_take": "#e74c3c",
    "reaction": "#2980b9",
}

LABEL_EMOJIS = {
    "analysis": "📊",
    "hot_take": "🔥",
    "reaction": "😱",
}

LABEL_DESCRIPTIONS = {
    "analysis": (
        "Structured argument backed by specific, verifiable evidence — statistics, "
        "historical comparisons, or tactical observations. Evidence does real argumentative work."
    ),
    "hot_take": (
        "Bold, confident opinion stated without supporting evidence. "
        "Asserts rather than argues. The claim would survive intact if you removed any stats mentioned."
    ),
    "reaction": (
        "Immediate emotional response to a specific event — excitement, frustration, "
        "disbelief, or joy. Fails the three-day test: wouldn't make sense posted days later."
    ),
}

# ── Prompt ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a classifier that categorizes NBA Reddit posts into exactly one of three labels.

Label definitions:

1. analysis — The post makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable. The post explains WHY something is true, not just THAT it is. Removing the evidence would weaken the claim.

2. hot_take — A bold, confident opinion stated without supporting evidence. The claim may be true or false, but the post asserts rather than argues. Statistics may be mentioned but are decorative, not argumentative. The claim would survive intact even if you removed the evidence.

3. reaction — An immediate emotional response to a specific event. Little to no argument — the post expresses excitement, frustration, disbelief, or joy about something that just happened. It fails the three-day test: it would not make sense posted three days after the event.

Decision rules:
- If removing the evidence weakens the claim → analysis
- If the claim survives evidence removal → hot_take
- If the post only makes sense as a response to a just-occurred event → reaction

Return ONLY a JSON object with this exact structure:
{
  "label": "<analysis|hot_take|reaction>",
  "confidence": {
    "analysis": <float 0-1>,
    "hot_take": <float 0-1>,
    "reaction": <float 0-1>
  },
  "reasoning": "<one sentence explaining the key signal>"
}
The three confidence values must sum to 1.0. No extra text outside the JSON."""


def classify(client, text: str) -> dict:
    """Call Groq and return parsed classification result."""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Classify this NBA post:\n\n{text}"},
        ],
        max_tokens=200,
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


def build_result_html(result: dict) -> str:
    label = result["label"]
    confidence_map = result["confidence"]
    reasoning = result.get("reasoning", "")
    confidence_pct = confidence_map.get(label, 0) * 100

    color = LABEL_COLORS.get(label, "#333")
    emoji = LABEL_EMOJIS.get(label, "")
    desc = LABEL_DESCRIPTIONS.get(label, "")

    bars = ""
    for lbl, score in sorted(confidence_map.items(), key=lambda x: -x[1]):
        bar_color = LABEL_COLORS.get(lbl, "#aaa")
        score_pct = score * 100
        weight = "bold" if lbl == label else "normal"
        bars += f"""
        <div style="margin-bottom: 10px;">
          <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
            <span style="font-weight: {weight}; font-size: 0.9em;">{LABEL_EMOJIS.get(lbl,'')} {lbl.replace('_', ' ')}</span>
            <span style="font-size: 0.9em;">{score_pct:.1f}%</span>
          </div>
          <div style="background: #e8e8e8; border-radius: 4px; height: 10px;">
            <div style="background: {bar_color}; width: {score_pct:.1f}%; height: 100%;
                        border-radius: 4px;"></div>
          </div>
        </div>"""

    reasoning_block = ""
    if reasoning:
        reasoning_block = f"""
        <div style="background: #f9f9f9; border-left: 3px solid {color};
                    padding: 10px 14px; border-radius: 0 6px 6px 0; margin-top: 14px;">
          <p style="margin: 0; font-size: 0.85em; color: #555;">
            <strong>Key signal:</strong> {reasoning}
          </p>
        </div>"""

    return f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; padding: 22px;
                border: 2px solid {color}; border-radius: 12px;">
      <h2 style="color: {color}; margin-top: 0; margin-bottom: 4px;">
        {emoji} {label.replace('_', ' ').upper()}
      </h2>
      <p style="color: #666; font-size: 0.88em; margin-top: 0;">{desc}</p>
      <p style="font-size: 1.05em; margin-bottom: 14px;">
        <strong>Confidence: {confidence_pct:.1f}%</strong>
      </p>
      <hr style="border: none; border-top: 1px solid #eee; margin: 12px 0;"/>
      <p style="margin-bottom: 8px; color: #888; font-size: 0.82em; text-transform: uppercase;
                letter-spacing: 0.05em;">All scores</p>
      {bars}
      {reasoning_block}
    </div>
    """


def main():
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Run: pip install gradio")
        return

    try:
        from groq import Groq
    except ImportError:
        print("Groq not installed. Run: pip install groq")
        return

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found.")
        print("  Copy .env.example to .env and add your key.")
        return

    client = Groq(api_key=api_key)
    print(f"Connected to Groq ({GROQ_MODEL})")

    def predict(text: str) -> str:
        if not text.strip():
            return "<p style='color:#888; font-family:sans-serif;'>Enter a post above to classify it.</p>"
        try:
            result = classify(client, text)
            return build_result_html(result)
        except json.JSONDecodeError as e:
            return f"<p style='color:red;'>JSON parse error: {e}</p>"
        except Exception as e:
            return f"<p style='color:red;'>Error: {e}</p>"

    examples = [
        "Wembanyama's block rate of 4.4 per 36 minutes is the highest for any player since prime Dikembe Mutombo. His defensive impact metrics put him in a tier by himself among centers.",
        "LeBron has been coasting on his reputation for three years. He doesn't play defense and his legacy is overblown. Mike was better at every meaningful position.",
        "DID YOU SEE THAT DUNK?! That was absolutely ridiculous. I've been watching basketball for 30 years and nothing has ever come close to that moment.",
        "Nikola Jokić's MVP awards are political. The voters are reacting against the LeBron era. Jokić is great but he's not a three-time MVP type of player.",
        "We survived overtime. My heart rate has been at 150 for the last hour. This team is going to give me health problems but it's worth every second.",
    ]

    with gr.Blocks(title="TakeMeter", theme=gr.themes.Soft()) as demo:
        gr.Markdown(f"""
        # 🏀 TakeMeter — NBA Discourse Classifier
        Classifies NBA Reddit posts as **analysis**, **hot\\_take**, or **reaction**
        using **Groq `{GROQ_MODEL}`** (zero-shot, no local model required).
        """)

        with gr.Row():
            with gr.Column(scale=1):
                text_input = gr.Textbox(
                    lines=6,
                    placeholder="Paste an NBA post here...",
                    label="NBA Post",
                )
                classify_btn = gr.Button("🏀 Classify", variant="primary")
                gr.Examples(
                    examples=examples,
                    inputs=text_input,
                    label="Example posts",
                )

            with gr.Column(scale=1):
                output_html = gr.HTML(label="Result")

        classify_btn.click(fn=predict, inputs=text_input, outputs=output_html)
        text_input.submit(fn=predict, inputs=text_input, outputs=output_html)

        gr.Markdown("""
        ---
        **Label definitions:**
        &nbsp; 📊 **analysis** — Structured argument with specific, verifiable evidence
        &nbsp; 🔥 **hot_take** — Bold opinion without supporting evidence
        &nbsp; 😱 **reaction** — Immediate emotional response to a specific event
        """)

    print("Starting TakeMeter at http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()